#!/usr/bin/env python3
"""
Outer Loop Bot — Nemotron Nano 12B VL drives SAN training improvements.

Loop:
  1. Check training status (logs, checkpoints, loss)
  2. Prompt 12B VL model with training state + eval results
  3. Model proposes {param, scale, add} weight edits or config changes
  4. Apply edits to checkpoint
  5. Re-evaluate (HumanEval / algorithm tests)
  6. Keep or revert based on improvement
  7. Repeat

Uses the local llama-server (Nemotron Nano 12B VL GGUF) on port 8189.
"""
import json
import os
import sys
import time
import subprocess
import glob
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path("/home/kenpeter/work/coder")
CKPT_DIR = ROOT / "checkpoints" / "san"
LOG = ROOT / "outer_loop_bot.log"
TRAIN_LOG = ROOT / "train_san.log"
EVAL_DIR = ROOT / "eval_results"

# NVIDIA API configuration
CHECK_INTERVAL = 1800  # seconds between loop iterations (30 minutes)

# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def query_hermes_agent(system_prompt, user_prompt, max_tokens=512, temperature=0.7):
    """Send a chat request to Hermes agent 1 via CLI."""
    import subprocess
    import json
    
    # Build the user prompt
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    
    try:
        result = subprocess.run(
            ["hermes", "-p", "agent1", "chat", "--oneshot", "-q", full_prompt],
            capture_output=True, text=True, timeout=120
        )
        output = result.stdout + result.stderr
        
        # Parse the Hermes response
        # The response format has a thinking section and then the answer
        # Look for the recommendation at the end
        lines = output.strip().split('\n')
        
        # Find the recommendation line (look for "Recommendation:" or similar)
        response_text = output.strip()
        
        # Try to extract JSON or a simple action
        # Look for CONTINUE/STOP/ADJUST in the response
        response_lower = response_text.lower()
        
        # Parse for action
        if "recommendation:" in response_lower.lower():
            # Extract after "recommendation:"
            pass
        
        # Return the full response text for parsing by parse_model_response
        return response_text
        
    except subprocess.TimeoutExpired:
        log("Hermes agent query timed out (>120s)")
        return None
    except Exception as e:
        log(f"Hermes agent query failed: {e}")
        return None


def search_web(query, limit=5):
    """Search the web for context on HumanEval failures or coding problems.

    Results are used ONLY as context — all weight edits must still be grounded
    in HumanEval@30 eval results from san_latest.pt.

    Uses urllib to call a public search endpoint. Falls back gracefully if
    no search API is configured.
    """
    import urllib.request, urllib.parse, json
    try:
        # DuckDuckGo HTML endpoint (no API key required)
        q = urllib.parse.quote(query)
        url = f"https://duckduckgo.com/html/?q={q}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            html = resp.read().decode("utf-8", errors="replace")
        # Very light extraction: grab result titles and snippets
        import re
        results = re.findall(r'<a rel="nofollow" class="result__a" href="([^"]+)">([^<]+)</a>', html)[:limit]
        lines = []
        for url, title in results:
            lines.append(f"- {title.strip()}: {url}")
        return "\n".join(lines) if lines else "No results found."
    except Exception as e:
        log(f"Web search failed: {e}")
        return None


def get_training_status():
    """Read latest training state from logs and checkpoints."""
    status = {
        "step": None,
        "loss": None,
        "running": False,
        "last_log_lines": [],
    }

    # Check if training process is running
    try:
        result = subprocess.run(["ps", "aux"], capture_output=True, text=True)
        for line in result.stdout.splitlines():
            if "train_san.py" in line and "grep" not in line:
                status["running"] = True
                break
    except Exception:
        pass

    # Read last lines of training log
    if TRAIN_LOG.exists():
        with open(TRAIN_LOG) as f:
            lines = f.readlines()
            status["last_log_lines"] = lines[-10:]
            # Parse last step/loss
            for line in reversed(lines):
                if "step" in line.lower() and "loss" in line.lower():
                    try:
                        parts = line.split("|")
                        for p in parts:
                            if "step" in p.lower():
                                status["step"] = p.strip().split(":")[-1].strip()
                            if "loss" in p.lower():
                                status["loss"] = p.strip().split(":")[-1].strip()
                    except Exception:
                        pass
                    break

    # Find latest checkpoint
    ckpts = sorted(CKPT_DIR.glob("san_latest*.pt"))
    if ckpts:
        status["latest_checkpoint"] = str(ckpts[-1])
        status["checkpoint_mtime"] = ckpts[-1].stat().st_mtime

    return status


def get_eval_results():
    """Read latest eval results."""
    results = {}
    if not EVAL_DIR.exists():
        return results
    for f in sorted(EVAL_DIR.glob("*.json")):
        try:
            with open(f) as fh:
                results[f.name] = json.load(fh)
        except Exception:
            pass
    return results


def run_eval():
    """Run HumanEval@30 on the current checkpoint before prompting the model."""
    ckpt = CKPT_DIR / "san_latest.pt"
    if not ckpt.exists():
        log("No checkpoint found — skipping eval.")
        return None

    import subprocess
    out_file = EVAL_DIR / f"humaneval_outer_bot_{int(__import__('time').time())}.json"
    EVAL_DIR.mkdir(exist_ok=True)

    log(f"Running HumanEval@30 on {ckpt}...")
    try:
        out_file_name = f"humaneval_outer_bot_{int(__import__('time').time())}.json"
        out_path = str(EVAL_DIR / out_file_name)
        result = subprocess.run(
            ["/usr/bin/python3", "eval_code.py", "--limit", "30", "--checkpoint", str(ckpt), "--out", out_path],
            capture_output=True, text=True, timeout=300, cwd=ROOT
        )
        if result.returncode == 0:
            log(f"Eval complete. Output: {out_file}")
            # Read the eval result
            if out_file.exists():
                with open(out_file) as f:
                    return json.load(f)
            return None
        else:
            log(f"Eval failed (exit {result.returncode}): {result.stderr[-500:]}")
            return None
    except subprocess.TimeoutExpired:
        log("Eval timed out (>300s) — skipping.")
        return None
    except Exception as e:
        log(f"Eval error: {e}")
        return None


def build_training_prompt(status, eval_results):
    """Build a prompt for the 12B VL model to analyze training state."""
    lines = []
    lines.append("You are an expert ML training coordinator for a SAN (Simple Attention Network) model.")
    lines.append("")
    lines.append("CURRENT TRAINING STATE:")
    lines.append(f"  Running: {status['running']}")
    lines.append(f"  Step: {status['step']}")
    lines.append(f"  Loss: {status['loss']}")
    lines.append(f"  Latest checkpoint: {status.get('latest_checkpoint', 'none')}")
    lines.append("")
    lines.append("RECENT TRAINING LOG:")
    for line in status["last_log_lines"][:5]:
        lines.append(f"  {line.strip()}")
    lines.append("")
    lines.append("EVAL RESULTS:")
    if eval_results:
        for name, data in eval_results.items():
            lines.append(f"  {name}: {json.dumps(data)[:500]}")
    else:
        lines.append("  No eval results found.")
    lines.append("")
    lines.append("TASK: Analyze the training state and recommend ONE of the following actions:")
    lines.append("  1. CONTINUE - training is healthy, no changes needed")
    lines.append("  2. ADJUST_LR - learning rate needs adjustment (specify new value)")
    lines.append("  3. ADJUST_CURRICULUM - change curriculum boost multipliers")
    lines.append("  4. WEIGHT_EDIT - apply {param, scale, add} edits to specific weights")
    lines.append("  5. SAVE_CHECKPOINT - force save a checkpoint")
    lines.append("  6. STOP - training is diverging, stop immediately")
    lines.append("")
    lines.append("Respond with a JSON object: {\"action\": \"...\", \"reason\": \"...\", \"details\": {}}")
    return "\n".join(lines)


def parse_model_response(response):
    """Parse the model's JSON response."""
    if not response:
        return None
    try:
        # Find JSON in the response
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(response[start:end])
    except Exception:
        pass
    return None


def apply_action(decision, status):
    """Execute the model's recommended action."""
    action = decision.get("action", "").upper()
    details = decision.get("details", {})
    reason = decision.get("reason", "")

    log(f"Model decision: {action} — {reason}")

    if action == "CONTINUE":
        log("Continuing training as-is.")
        return True

    elif action == "STOP":
        log("Stopping training per model recommendation.")
        subprocess.run(["pkill", "-f", "train_san.py"])
        return False

    elif action == "SAVE_CHECKPOINT":
        ckpt = status.get("latest_checkpoint")
        if ckpt:
            backup = CKPT_DIR / f"san_latest_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt"
            shutil.copy2(ckpt, backup)
            log(f"Checkpoint backed up to {backup}")
        return True

    elif action == "ADJUST_LR":
        new_lr = details.get("new_lr")
        if new_lr:
            log(f"Would adjust LR to {new_lr} (manual config change needed in train_san.py)")
        return True

    elif action == "WEIGHT_EDIT":
        log(f"Weight edit proposed: {json.dumps(details)[:200]}")
        # Weight editing would go here — apply {param, scale, add} to checkpoint
        log("Weight edit not auto-applied — requires manual verification.")
        return True

    elif action == "ADJUST_CURRICULUM":
        log(f"Curriculum adjustment proposed: {json.dumps(details)}")
        return True

    else:
        log(f"Unknown action: {action}")
        return True


# ════════════════════════════════════════════════════════════════════════════
# Main Loop
# ════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are an expert ML training coordinator for a SAN (Simple Attention Network) model. Your job is to monitor training and recommend actions to improve loss and evaluation scores. You have access to training logs, checkpoint info, and eval results. Always respond with valid JSON in the format: {"action": "CONTINUE|STOP|ADJUST_LR|ADJUST_CURRICULUM|WEIGHT_EDIT|SAVE_CHECKPOINT", "reason": "your reason", "details": {...}}. Be conservative — prefer CONTINUE unless there's clear evidence of problems."""


def query_hermes_agent(system_prompt, user_prompt, max_tokens=512, temperature=0.7):
    """Send a chat request to Hermes agent 1 via CLI."""
    import subprocess
    import json
    
    # Build the full prompt
    full_prompt = f"{system_prompt}\n\nUSER CONTEXT:\n{user_prompt}"
    
    try:
        result = subprocess.run(
            ["hermes", "-p", "agent1", "chat", "--oneshot", "-q", full_prompt],
            capture_output=True, text=True, timeout=120
        )
        output = result.stdout + result.stderr
        return output.strip()
        
    except subprocess.TimeoutExpired:
        log("Hermes agent query timed out (>120s)")
        return None
    except Exception as e:
        log(f"Hermes agent query failed: {e}")
        return None


def parse_model_response(response):
    """Parse the model's JSON response from Hermes agent."""
    if not response:
        return None
    try:
        # Find JSON in the response
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(response[start:end])
    except Exception:
        pass
    # Try to find action text
    lower = response.lower()
    if "continue" in lower and "stop" not in lower:
        return {"action": "CONTINUE", "reason": "Hermes recommendation"}
    elif "stop" in lower:
        return {"action": "STOP", "reason": "Hermes recommendation"}
    return None


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Outer Loop Bot for SAN training")
    parser.add_argument("--once", action="store_true", help="Run one iteration then exit (for cron)")
    args = parser.parse_args()

    log("=" * 60)
    log("Outer Loop Bot started — Hermes agent 1 driving SAN training")
    log("=" * 60)

    loop_count = 0
    while True:
        loop_count += 1
        log(f"\n--- Loop iteration {loop_count} ---")

        # 1. Check training status
        status = get_training_status()
        log(f"Training: running={status['running']}, step={status['step']}, loss={status['loss']}")

        # 2. Run HumanEval@30 first (eval before decision)
        fresh_eval = run_eval()

        # 3. Get eval results (fresh eval merged with existing)
        eval_results = get_eval_results()
        if fresh_eval:
            eval_results[f"humaneval_outer_bot_{int(__import__('time').time())}.json"] = fresh_eval

        # 3. Prompt Hermes agent 1 for decision
        prompt = build_training_prompt(status, eval_results)
        response = query_hermes_agent(SYSTEM_PROMPT, prompt)

        if response:
            log(f"Hermes agent response: {response[:300]}...")
            decision = parse_model_response(response)
            if decision:
                # 4. Apply action
                should_continue = apply_action(decision, status)
                if not should_continue:
                    log("Training stopped. Exiting loop.")
                    break
            else:
                log("Failed to parse model response as JSON — skipping action.")
        else:
            log("No Hermes agent response — skipping this iteration.")

        # 5. If --once, exit after one iteration
        if args.once:
            log("Single run complete. Exiting.")
            break

        # 6. Wait before next iteration
        log(f"Sleeping {CHECK_INTERVAL}s before next iteration...")
        time.sleep(CHECK_INTERVAL)


if __name__ == "__main__":
    main()
