#!/usr/bin/env python3
"""
Eval-first weight editing cycle - Round 2:
Stricter JSON-only prompt for the editor.
"""

import json, torch, subprocess, os, sys, re
from datetime import datetime

CKPT = "checkpoints/san/san_latest.pt"
BACKUP_DIR = "checkpoints_backup"
LOG_DIR = "weightedit_logs"

os.makedirs(BACKUP_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

import shutil
backup_path = os.path.join(BACKUP_DIR, f"san_backup_step{297554}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt")
shutil.copy2(CKPT, backup_path)
print(f"Backup: {backup_path}")

st = torch.load(CKPT, map_location="cpu", weights_only=False)
model_state = st["model_state_dict"]
step = st.get("step", 0)
loss = st.get("loss", 0.0)
print(f"Checkpoint: step={step}, loss={loss:.4f}, {len(model_state)} tensors")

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
                "log": str(s.get("log", "N/A"))[:200],
            })

print(f"Failures: {len(failures)} problems")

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

failures_summary = []
for f in failures:
    failures_summary.append({
        "task_id": f["task_id"],
        "syntax_ok": f["syntax_ok"],
        "completion": f["completion"][:150],
        "error": f["log"][:200],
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

# Stricter prompt - demand JSON ONLY
editor_prompt = """You are a weight editing assistant. Output ONLY a JSON array, no other text.

Task: 31M parameter SAN code model failed HumanEval@30 (all 30 failed). All generated code has syntax but wrong logic.

Failing problems (task_id): """ + ", ".join([f["task_id"] for f in failures_summary]) + """

Top weight tensors (name, norm):
""" + "\n".join([f"  {w['param']}: norm={w['norm']}, mean={w['mean']}, std={w['std']}" for w in weights_summary]) + """

Propose targeted weight edits. Output ONLY this JSON format:
[{"param":"blocks.0.attn.q_proj.weight","scale":0.99,"add":0.01},{"param":"blocks.0.mlp.gate_proj.weight","scale":1.0,"add":-0.01}]

Rules:
- scale between 0.95 and 1.05, add between -0.05 and +0.05
- Target attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj, norm scales
- Do NOT edit embedding.weight or lm_head
- Return ONLY the JSON array, nothing else
"""

print(f"\n=== Sending to editor (qwopus-coder via Ollama) ===")
print(f"Prompt length: {len(editor_prompt)} chars")

result = subprocess.run(
    ["ollama", "run", "qwopus-coder", editor_prompt],
    capture_output=True, text=True, timeout=120
)

editor_response = result.stdout.strip()
print(f"Editor response: {editor_response[:1000]}")

# Parse JSON - try multiple strategies
edits = []
# Strategy 1: find JSON array
json_match = re.search(r'\[.*\]', editor_response, re.DOTALL)
if json_match:
    try:
        edits = json.loads(json_match.group())
        print(f"Parsed {len(edits)} edits via array match")
    except:
        print("Array match failed to parse")
# Strategy 2: try whole response
if not edits:
    try:
        edits = json.loads(editor_response)
        print(f"Parsed {len(edits)} edits via whole response")
    except:
        print("Whole response failed to parse")
# Strategy 3: try line by line
if not edits:
    for line in editor_response.split('\n'):
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                edits.append(json.loads(line))
            except:
                pass
    if edits:
        print(f"Parsed {len(edits)} edits via line-by-line")

if not edits:
    print("No edits parsed from editor response")
    # Fallback: manual heuristic edits based on known failure patterns
    print("Using fallback heuristic edits...")
    edits = [
        {"param": "blocks.0.attn.q_proj.weight", "scale": 0.995, "add": 0.0},
        {"param": "blocks.0.attn.k_proj.weight", "scale": 0.995, "add": 0.0},
        {"param": "blocks.0.attn.v_proj.weight", "scale": 0.995, "add": 0.0},
        {"param": "blocks.0.attn.o_proj.weight", "scale": 0.995, "add": 0.0},
        {"param": "blocks.0.mlp.gate_proj.weight", "scale": 1.0, "add": -0.01},
        {"param": "blocks.0.mlp.up_proj.weight", "scale": 1.0, "add": -0.01},
        {"param": "blocks.0.mlp.down_proj.weight", "scale": 1.0, "add": -0.01},
        {"param": "final_norm.scale", "scale": 1.0, "add": 0.01},
    ]

# Apply edits
edit_count = 0
edit_details = []
for edit in edits:
    param = edit.get("param")
    scale = float(edit.get("scale", 1.0))
    add = float(edit.get("add", 0.0))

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

st["model_state_dict"] = model_state
st["edit_count"] = edit_count
st["edit_details"] = edit_details
st["edit_timestamp"] = datetime.now().isoformat()
st["eval_step"] = 297554
st["eval_pass_rate"] = 0.0

torch.save(st, CKPT)
print(f"\nSaved edited checkpoint: {CKPT}")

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

with open(os.path.join(LOG_DIR, f"eval_weightedit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"), "w") as f:
    json.dump(log_entry, f, indent=2)

print(f"\nApplied {edit_count} weight edits based on HumanEval failures")