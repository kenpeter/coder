#!/usr/bin/env python3
"""
RSI Step — standalone Recursive Self-Improvement runner.
Runs every 30 minutes via cron, independent of training steps.

Flow:
1. Run HumanEval@30 on san_latest.pt via eval_code.py
2. Parse pass@1 and collect failures
3. Build weight fingerprint (top 40 tensors by norm)
4. Call Agent 1 via Hermes CLI for {param, scale, add} edit proposals
5. Apply edits in place to san_latest.pt
6. Update rsi_state.json with results
"""

import json
import os
import re
import subprocess
import sys
import torch

CKPT_PATH = "checkpoints/san/san_latest.pt"
EVAL_OUT = "eval_results/rsi_step_latest.json"
RSI_STATE_PATH = "eval_results/rsi_state.json"
HERMES_CLI = "/home/kenpeter/.local/bin/hermes"
CODER_DIR = os.path.dirname(os.path.abspath(__file__))


def run_humaneval():
    """Run HumanEval@30 and return (pass1, failures)."""
    cmd = [
        sys.executable, "eval_code.py",
        "--checkpoint", CKPT_PATH,
        "--limit", "30", "--samples", "1",
        "--temperature", "0.0",
        "--max-new-tokens", "256",
        "--timeout", "30",
        "--device", "cuda",
        "--out", EVAL_OUT,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600, cwd=CODER_DIR)

    pass1 = None
    failures = []
    for line in result.stdout.splitlines():
        if "pass@1:" in line:
            try:
                pass1 = float(line.split("pass@1:")[1].strip().split()[0])
            except Exception:
                pass
        if "pass@1:" in line or "SUMMARY" in line or "syntax_valid_rate:" in line:
            print(f"  [EVAL] {line.strip()}", flush=True)

    if os.path.exists(os.path.join(CODER_DIR, EVAL_OUT)):
        try:
            with open(os.path.join(CODER_DIR, EVAL_OUT)) as f:
                eval_data = json.load(f)
            for r in eval_data.get("results", []):
                for s in r.get("samples", []):
                    if not s.get("passed"):
                        failures.append({
                            "task_id": r.get("task_id", ""),
                            "completion": s.get("completion", ""),
                            "syntax_ok": s.get("syntax_ok", False),
                            "error": str(s.get("log", "N/A"))[:300],
                        })
        except Exception as e:
            print(f"  [EVAL] Could not parse eval output: {e}", flush=True)

    return pass1, failures


def build_weight_fingerprint():
    """Load checkpoint and return top 40 tensors by norm."""
    st = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    model_state = st.get("model_state_dict", {})
    fp = []
    for name, tensor in model_state.items():
        if tensor.dtype.is_floating_point:
            fp.append({
                "param": name,
                "shape": list(tensor.shape),
                "norm": float(tensor.norm().item()),
                "mean": float(tensor.mean().item()),
                "std": float(tensor.std().item()),
            })
    fp.sort(key=lambda x: -x["norm"])
    return st, model_state, fp[:40]


def call_agent1(failures, top_weights):
    """Call Agent 1 via Hermes CLI for weight edit proposals."""
    editor_prompt = """You are a weight editing assistant for a 31M parameter Simple Attention Network (SAN) code model.

The model failed HumanEval@30 (pass@1 = 0.0).

FAILING PROBLEMS:
"""
    for f in failures[:30]:
        editor_prompt += f"\n- {f['task_id']}: syntax_ok={f['syntax_ok']}\n  completion: {f['completion'][:200]}\n  error: {f['error']}\n"

    editor_prompt += "\nWEIGHT FINGERPRINT (top 40 tensors by norm):\n"
    for w in top_weights:
        editor_prompt += f"\n- {w['param']}: norm={w['norm']:.4f}, mean={w['mean']:.4f}, std={w['std']:.4f}, shape={w['shape']}"

    editor_prompt += """
TASK: Propose targeted weight edits as a JSON array. Each object: {"param": "...", "scale": <float>, "add": <float>}
Rules: scale between 0.95 and 1.05, add between -0.05 and +0.05. Target attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp weights, norm scales. Do NOT edit embedding.weight or lm_head. Return ONLY the JSON array, no prose."""

    try:
        result = subprocess.run(
            [HERMES_CLI, "-p", "agent1", "chat", "--oneshot", "-q", editor_prompt],
            capture_output=True, text=True, timeout=180,
            cwd=CODER_DIR,
        )
        editor_response = result.stdout
        json_match = re.search(r'\[.*\]', editor_response, re.DOTALL)
        if json_match:
            edits = json.loads(json_match.group())
        else:
            edits = json.loads(editor_response)
        print(f"  [RSI] Agent 1 proposed {len(edits)} edits", flush=True)
        return edits
    except Exception as e:
        print(f"  [RSI] Agent 1 CLI call failed: {e}", flush=True)
        return []


def apply_edits(model_state, edits, st):
    """Apply edits in place and save checkpoint."""
    edit_count = 0
    if edits:
        for edit in edits:
            param = edit.get("param")
            scale = float(edit.get("scale", 1.0))
            add = float(edit.get("add", 0.0))
            if param not in model_state:
                continue
            tensor = model_state[param]
            if not tensor.dtype.is_floating_point:
                continue
            model_state[param] = tensor * scale + add
            edit_count += 1

        st["model_state_dict"] = model_state
        torch.save(st, CKPT_PATH)
        print(f"  [RSI] Applied {edit_count} AI-proposed weight edits", flush=True)
    return edit_count


def main():
    print(f"[RSI] Starting RSI step at {os.path.basename(CODER_DIR)}", flush=True)

    # 1. Run HumanEval@30
    pass1, failures = run_humaneval()
    print(f"  [RSI] pass@1 = {pass1}, {len(failures)} failures", flush=True)

    # 2. Build weight fingerprint
    st, model_state, top_weights = build_weight_fingerprint()
    step = st.get("step", 0)
    loss = st.get("loss", 0.0)
    print(f"  [RSI] Checkpoint: step={step}, loss={loss:.4f}", flush=True)

    # 3. Call Agent 1 for edit proposals
    edits = call_agent1(failures, top_weights)

    # 4. Apply edits in place
    edit_count = apply_edits(model_state, edits, st)

    # 5. Update RSI state
    rsi_state = {
        "best_pass1": pass1 or 0.0,
        "prev_pass1": pass1 or 0.0,
        "edit_count": edit_count,
        "last_eval_step": step,
        "last_loss": loss,
        "num_failures": len(failures),
    }
    with open(os.path.join(CODER_DIR, RSI_STATE_PATH), "w") as f:
        json.dump(rsi_state, f, indent=2)
    print(f"  [RSI] State saved to {RSI_STATE_PATH}", flush=True)
    print("[RSI] Done.", flush=True)


if __name__ == "__main__":
    main()
