#!/usr/bin/env python3
"""
Create docstring-rich Python .bin shards for curriculum training.
Tokenizes local Python files containing docstrings and saves as uint16 .bin
shards in _shards_code_gold/ for the curriculum data mix.
"""
import os
import sys
import glob
import numpy as np
from pathlib import Path

sys.path.insert(0, "/home/kenpeter/work/coder")
from transformers import AutoTokenizer

TOKENIZER = "HuggingFaceTB/SmolLM2-135M"
SEQ_LEN = 2048
OUTPUT_DIR = Path("/home/kenpeter/work/data/_shards_final/_shards_code_gold")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Collect Python files with docstrings from local system
python_files = []

# Local project files
for root in ["/home/kenpeter/work/coder", "/home/kenpeter/bin", "/home/kenpeter/.nemoclaw/source"]:
    for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        if "__pycache__" in f or ".hermes" in f or "site-packages" in f:
            continue
        try:
            with open(f, "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()
            if '"""' in content or "'''" in content:
                python_files.append(f)
        except Exception:
            pass

print(f"Found {len(python_files)} Python files with docstrings")

# Tokenize and create shards
tok = AutoTokenizer.from_pretrained(TOKENIZER, trust_remote_code=True)
all_tokens = []

for fpath in python_files:
    try:
        with open(fpath, "r", encoding="utf-8", errors="ignore") as fh:
            content = fh.read()
        tokens = tok.encode(content)
        all_tokens.extend(tokens)
        all_tokens.append(tok.eos_token_id)  # separator between files
    except Exception as e:
        print(f"  skip {fpath}: {e}")

print(f"Total tokens: {len(all_tokens):,}")

# Save as .bin shards (200M tokens each ≈ 100 sequences of 2048)
shard_size = 200_000_000
n_shards = (len(all_tokens) + shard_size - 1) // shard_size

for i in range(n_shards):
    start = i * shard_size
    end = min(start + shard_size, len(all_tokens))
    tokens = np.array(all_tokens[start:end], dtype=np.uint16)
    shard_name = f"docstring-py-{i:05d}.bin"
    shard_path = OUTPUT_DIR / shard_name
    tokens.tofile(shard_path)
    print(f"  {shard_name}: {len(tokens):,} tokens ({len(tokens)/SEQ_LEN:.0f} sequences)")

print(f"\nCreated {n_shards} docstring-rich Python shards in {OUTPUT_DIR}")