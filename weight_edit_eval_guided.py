#!/usr/bin/env python3
"""
Eval-first weight editing cycle:
1. Load HumanEval failures + weight fingerprint from previous run
2. Send to qwopus-coder (Ollama) as editor
3. Get back proposed {param, scale, add} edits
4. Apply edits in place to san_latest.pt
5. Log everything
"""

import json, torch, subprocess, os, sys
from datetime import datetime

CKPT = "checkpoints/san/san_latest.pt"
BACKUP_DIR = "checkpoints_backup"
LOG_DIR = "weightedit_logs"
LOG_FILE = os.path.join(LOG_DIR, f"eval_weightedit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

os.makedirs(BACKUP_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

import shutil
backup_path = os.path.join(BACKUP_DIR, f"san_backup_step{297554}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt")
shutil.copy2(CKPT, backup_path)
print(f"Backup: {backup_path}")

# ---- Load checkpoint ----
st = torch.load(CKPT, map_location="cpu", weights_only=False)
model_state = st["model_state_dict"]
step = st.get("step", 0)
loss = st.get("loss", 0.0)
print(f"Checkpoint: step={step}, loss={loss:.4f}, {len(model_state)} tensors")

# ---- Load failure data ----
with open("eval_results/humaneval_step297554.json") as f:
    data = json.load(f)

failures = []
for r in data["results"]:
    for s in r["samples"]:
        if not s["passed"]:
            failures.append({
                "task_id": r["task_id"],
                "completion": s["completion"],
                "syntax_ok": s["syntax_ok"],
                "log": s.get("log", "N/A"),
            })

print(f"Failures: {len(failures)} problems")

# ---- Build weight fingerprint ----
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

# ---- Build prompt for editor ----
failures_summary = []
for f in failures:
    failures_summary.append({
        "task_id": f["task_id"],
        "syntax_ok": f["syntax_ok"],
        "completion": f["completion"][:200],
        "error": str(f["log"])[:300],
    })

top_weights = fp[:30]
weights_summary = []
for f in top_weights:
    weights_summary.append({
        "param": f["param"],
        "shape": f["shape"],
        "norm": round(f["norm"], 4),
        "mean": round(f["mean"], 4),
        "std": round(f["std"], 4),
    })

editor_prompt = f"""You are a weight editing assistant for a 31M parameter Simple Attention Network (SAN) code model.

The model failed HumanEval@30 (all 30 problems failed, pass@1=0.0). Syntax validity is 93% (model generates valid Python structure but logic is wrong).

FAILING PROBLEMS (all 30):
"""
for f in failures_summary:
    editor_prompt += f"\n- {f['task_id']}: syntax_ok={f['syntax_ok']}\n  completion: {f['completion']}\n  error: {f['error']}\n"

editor_prompt += f"""
WEIGHT FINGERPRINT (top 30 tensors by norm):
"""
for w in weights_summary:
    editor_prompt += f"\n- {w['param']}: norm={w['norm']}, mean={w['mean']}, std={w['std']}, shape={w['shape']}"

editor_prompt += """
TASK: Propose targeted weight edits as a JSON array of objects with keys:
  - "param": exact parameter name from the fingerprint above
  - "scale": multiply existing weight by this factor (default 1.0)
  - "add": add this value to the weight (default 0.0)

Guidelines:
- Small changes: scale between 0.95 and 1.05, add between -0.05 and +0.05
- Target attention projections (q_proj, k_proj, v_proj, o_proj) if attention patterns are wrong
- Target MLP weights (gate_proj, up_proj, down_proj) if reasoning logic is wrong
- Target norm scales if activations are unstable
- Do NOT edit embedding.weight or lm_head (would break tokenization)
- Return ONLY the JSON array, no explanation

Return format: [{{"param": "blocks.0.attn.q_proj.weight", "scale": 0.99, "add": 0.01}}, ...]
"""

print("\n=== Sending to editor (qwopus-coder via Ollama) ===")
print(f"Prompt length: {len(editor_prompt)} chars")

result = subprocess.run(
    ["ollama", "run", "qwopus-coder", editor_prompt],
    capture_output=True, text=True, timeout=120
)

editor_response = result.stdout.strip()
print(f"Editor response length: {len(editor_response)} chars")
print(f"Editor output: {editor_response[:500]}...")

# Parse edits from response
try:
    # Try to find JSON array in response
    import re
    json_match = re.search(r'\[.*\]', editor_response, re.DOTALL)
    if json_match:
        edits = json.loads(json_match.group())
    else:
        edits = json.loads(editor_response)
    print(f"Parsed {len(edits)} edits from editor")
except Exception as e:
    print(f"Failed to parse editor response: {e}")
    print(f"Raw response: {editor_response[:1000]}")
    edits = []

# ---- Apply edits ----
edit_count = 0
edit_details = []
for edit in edits:
    param = edit.get("param")
    scale = edit.get("scale", 1.0)
    add = edit.get("add", 0.0)

    if param not in model_state:
        print(f"  SKIP: {param} not in checkpoint")
        continue

    tensor = model_state[param]
    if not tensor.dtype.is_floating_point:
        print(f"  SKIP: {param} not floating point")
        continue

    old_norm = float(tensor.norm().item())
    new_tensor = tensor * scale + add
    new_norm = float(new_tensor.norm().item())

    model_state[param] = new_tensor
    edit_count += 1
    edit_details.append({
        "param": param,
        "scale": scale,
        "add": add,
        "old_norm": old_norm,
        "new_norm": new_norm,
    })
    print(f"  EDIT: {param} scale={scale} add={add} norm {old_norm:.4f}->{new_norm:.4f}")

# ---- Save ----
st["model_state_dict"] = model_state
st["edit_count"] = edit_count
st["edit_details"] = edit_details
st["edit_timestamp"] = datetime.now().isoformat()
st["eval_step"] = 297554
st["eval_pass_rate"] = 0.0

torch.save(st, CKPT)
print(f"\nSaved edited checkpoint: {CKPT}")

# ---- Log ----
log_entry = {
    "timestamp": datetime.now().isoformat(),
    "step": step,
    "eval_step": 297554,
    "eval_pass_rate": 0.0,
    "num_failures": len(failures),
    "edit_count": edit_count,
    "edit_details": edit_details,
    "checkpoint": CKPT,
    "backup": backup_path,
}

with open(LOG_FILE, "w") as f:
    json.dump(log_entry, f, indent=2)
print(f"Log saved: {LOG_FILE}")
print(f"\nApplied {edit_count} weight edits based on HumanEval failures")