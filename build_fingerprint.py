#!/usr/bin/env python3
"""Build failure report + weight fingerprint for editor."""
import json, torch

with open('eval_results/humaneval_step297554.json') as f:
    data = json.load(f)

st = torch.load('checkpoints/san/san_latest.pt', map_location='cpu', weights_only=False)
model_state = st['model_state_dict']

failures = []
for r in data['results']:
    for s in r['samples']:
        if not s['passed']:
            failures.append({
                'task_id': r['task_id'],
                'completion': s['completion'],
                'syntax_ok': s['syntax_ok'],
                'log': s.get('log', 'N/A'),
            })

print(f'Total failures: {len(failures)}')
print()

for i, f in enumerate(failures):
    print(f"[{i+1}/30] {f['task_id']}")
    print(f"  passed={s['passed'] if False else 'False'} syntax_ok={f['syntax_ok']}")
    print(f"  completion: {f['completion'][:200]}")
    log = str(f['log'])
    print(f"  error: {log[:200]}")
    print()

print("=== WEIGHT FINGERPRINT (top 25 by norm) ===")
fp = []
for name, tensor in model_state.items():
    if tensor.dtype.is_floating_point:
        fp.append({
            'param': name,
            'shape': list(tensor.shape),
            'norm': float(tensor.norm().item()),
            'mean': float(tensor.mean().item()),
            'std': float(tensor.std().item()),
        })
fp.sort(key=lambda x: -x['norm'])
for f in fp[:25]:
    print(f"  {f['param']:45s} norm={f['norm']:.4f} mean={f['mean']:+.4f} std={f['std']:.4f} shape={f['shape']}")
