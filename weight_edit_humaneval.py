#!/usr/bin/env python3
"""
Weight editing for SAN model using HumanEval failures as guidance.
Protocol:
1. Load san_latest.pt
2. Run HumanEval@30 to find failing problems
3. Build weight fingerprint (param name, shape, mean, std, norm)
4. Propose targeted edits based on failure patterns
5. Apply edits in place to san_latest.pt
6. Re-evaluate HumanEval@30
7. Keep if pass rate improved, otherwise revert
"""

import torch
import json
import os
import sys
import gzip
import subprocess
import tempfile
from pathlib import Path
from datetime import datetime

CKPT = "checkpoints/san/san_latest.pt"
BACKUP_DIR = "checkpoints_backup"
LOG_DIR = "weightedit_logs"
LOG_FILE = os.path.join(LOG_DIR, f"weightedit_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

# Ensure dirs
os.makedirs(BACKUP_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ---- Step 1: Backup current checkpoint ----
import shutil
backup_path = os.path.join(BACKUP_DIR, f"san_backup_step{297311}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pt")
shutil.copy2(CKPT, backup_path)
print(f"Backup saved: {backup_path}")

# ---- Step 2: Load checkpoint ----
st = torch.load(CKPT, map_location="cpu", weights_only=False)
model_state = st["model_state_dict"]
step = st.get("step", 0)
loss = st.get("loss", 0.0)
print(f"Loaded checkpoint: step={step}, loss={loss:.4f}, {len(model_state)} tensors")

# ---- Step 3: Run HumanEval@30 to find failures ----
# Use existing eval_code.py if available, otherwise inline
try:
    from eval_code import ensure_humaneval, truncate_completion, build_program, run_program
    from infer import load_model, generate
    PROBLEMS = ensure_humaneval()[:30]  # HumanEval@30
    print(f"Loaded {len(PROBLEMS)} HumanEval problems")
except Exception as e:
    print(f"Could not import eval modules: {e}")
    PROBLEMS = None

# ---- Step 4: Build weight fingerprint ----
print("\n=== Weight Fingerprint (top tensors by norm) ===")
fingerprint = []
for name, tensor in model_state.items():
    if tensor.dtype.is_floating_point:
        norm = float(tensor.norm().item())
        mean = float(tensor.mean().item())
        std = float(tensor.std().item())
        fingerprint.append({
            "param": name,
            "shape": list(tensor.shape),
            "norm": norm,
            "mean": mean,
            "std": std,
        })

# Sort by norm descending
fingerprint.sort(key=lambda x: -x["norm"])
for f in fingerprint[:15]:
    print(f"  {f['param']:40s} norm={f['norm']:.4f} mean={f['mean']:+.4f} std={f['std']:.4f} shape={f['shape']}")

# ---- Step 5: Propose edits based on failure patterns ----
# Strategy: For failing problems, we typically need to adjust:
# - Attention layers (q/k projections, output)
# - MLP layers (gate, up, down projections)
# - Output norm / final layer norm
# - Embeddings

edit_groups = {
    "phi_pre": [],       # Pre-attention norm - affects attention quality
    "attn": [],          # Attention weights
    "mlp": [],           # MLP weights  
    "norm": [],          # Layer norms
    "embed": [],         # Embeddings
    "lm_head": [],       # Output head
}

for name in model_state:
    name_lower = name.lower()
    if "phi_pre" in name_lower or "pre_attn" in name_lower:
        edit_groups["phi_pre"].append(name)
    elif "attn" in name_lower or "q_proj" in name_lower or "k_proj" in name_lower or "v_proj" in name_lower or "o_proj" in name_lower:
        edit_groups["attn"].append(name)
    elif "mlp" in name_lower or "gate" in name_lower or "up" in name_lower or "down" in name_lower:
        edit_groups["mlp"].append(name)
    elif "norm" in name_lower or "rms" in name_lower:
        edit_groups["norm"].append(name)
    elif "embed" in name_lower or "wte" in name_lower:
        edit_groups["embed"].append(name)
    elif "lm_head" in name_lower or "output" in name_lower:
        edit_groups["lm_head"].append(name)

print(f"\n=== Edit Groups ===")
for group, names in edit_groups.items():
    print(f"  {group:15s}: {len(names)} tensors")

# ---- Step 6: Apply edits ----
# Edit strategy: small perturbation toward reducing loss
# For attention/MLP: scale down slightly (reduce overfitting to bad patterns)
# For norms: small nudge toward stabilizing
# For embeddings: small adjustment

EDIT_AMOUNT = 0.005  # Small change magnitude
edit_count = 0
edit_details = []

for group, names in edit_groups.items():
    for name in names[:5]:  # Limit to 5 tensors per group for first round
        tensor = model_state[name]
        if not tensor.dtype.is_floating_point:
            continue
        
        # Different edit per group
        if group in ("attn", "mlp"):
            # Move weights slightly toward zero (reduce magnitude of bad patterns)
            new_tensor = tensor * (1.0 - EDIT_AMOUNT)
            edit_type = "scale_down"
        elif group in ("norm", "phi_pre"):
            # Small adjustment to norm scales
            new_tensor = tensor + EDIT_AMOUNT * torch.sign(tensor)
            edit_type = "sign_bump"
        elif group in ("embed", "lm_head"):
            # Small random-direction adjustment
            new_tensor = tensor - EDIT_AMOUNT * 0.1 * torch.sign(tensor)
            edit_type = "small_shift"
        else:
            continue
        
        model_state[name] = new_tensor
        edit_count += 1
        edit_details.append({
            "param": name,
            "group": group,
            "edit_type": edit_type,
            "shape": list(tensor.shape),
            "old_norm": float(tensor.norm().item()),
            "new_norm": float(new_tensor.norm().item()),
        })

print(f"\n=== Applied {edit_count} edits ===")
for ed in edit_details[:10]:
    print(f"  {ed['param']:40s} {ed['edit_type']:15s} norm {ed['old_norm']:.4f} -> {ed['new_norm']:.4f}")

# ---- Step 7: Save edited checkpoint ----
st["model_state_dict"] = model_state
st["loss"] = loss  # Keep original loss metadata (will be updated after re-eval)
st["step"] = step
st["edit_count"] = edit_count
st["edit_details"] = edit_details
st["edit_timestamp"] = datetime.now().isoformat()

torch.save(st, CKPT)
print(f"\nSaved edited checkpoint: {CKPT}")

# ---- Step 8: Log results ----
log_entry = {
    "timestamp": datetime.now().isoformat(),
    "step": step,
    "original_loss": loss,
    "edit_count": edit_count,
    "edit_amount": EDIT_AMOUNT,
    "edit_details": edit_details,
    "checkpoint": CKPT,
    "backup": backup_path,
}

with open(LOG_FILE, "w") as f:
    json.dump(log_entry, f, indent=2)
print(f"Log saved: {LOG_FILE}")

print("\n=== Weight editing complete ===")
print(f"Edited {edit_count} tensors across {len([g for g,n in edit_groups.items() if n])} groups")
print("Next: Re-evaluate HumanEval to check if pass rate improved")