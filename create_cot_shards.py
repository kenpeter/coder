#!/usr/bin/env python3
"""Create CoT (Chain-of-Thought) .bin shard files for each difficulty tier.

Generates Python source code with embedded reasoning comments (# Step N:),
tokenizes with SmolLM2 tokenizer, and saves as uint16 .bin files.
"""
import json
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer

BASE = Path("/home/kenpeter/work/data/_shards_final")
TOKENIZER = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M", trust_remote_code=True)

# CoT examples per tier — simple problems with step-by-step reasoning
COT_EXAMPLES = {
    "_shards_code_easy_cot": [
        # Easy: simple comparison, single loop
        """
# Step 1: Read the list of numbers and the threshold value
# Step 2: Compare each number to every other number
# Step 3: Return True if any pair is closer than threshold
def has_close_elements(numbers: List[float], threshold: float) -> bool:
    for idx, elem in enumerate(numbers):
        for idx2, elem2 in enumerate(numbers):
            if idx != idx2 and abs(elem - elem2) < threshold:
                return True
    return False
""",
        """
# Step 1: Start with the first element as the minimum
# Step 2: Scan through the rest of the list
# Step 3: Update minimum whenever a smaller value is found
def find_min(numbers: List[int]) -> int:
    min_val = numbers[0]
    for n in numbers:
        if n < min_val:
            min_val = n
    return min_val
""",
    ],
    "_shards_code_medium_cot": [
        # Medium: two-pointer, sorting, hash map
        """
# Step 1: Sort the input array to enable two-pointer scan
# Step 2: Initialize left pointer at start, right pointer at end
# Step 3: Move pointers inward based on sum comparison with target
def two_sum_sorted(numbers: List[int], target: int) -> List[int]:
    numbers.sort()
    left, right = 0, len(numbers) - 1
    while left < right:
        current_sum = numbers[left] + numbers[right]
        if current_sum == target:
            return [left, right]
        elif current_sum < target:
            left += 1
        else:
            right -= 1
    return []
""",
        """
# Step 1: Create a hash map to store value-to-index mapping
# Step 2: Iterate through the array once
# Step 3: For each element, check if complement exists in hash map
def two_sum_hash(numbers: List[int], target: int) -> List[int]:
    seen = {}
    for i, num in enumerate(numbers):
        complement = target - num
        if complement in seen:
            return [seen[complement], i]
        seen[num] = i
    return []
""",
    ],
    "_shards_code_hard_cot": [
        # Hard: dynamic programming, recursion
        """
# Step 1: Define the recurrence — fib(n) = fib(n-1) + fib(n-2)
# Step 2: Base cases — fib(0) = 0, fib(1) = 1
# Step 3: Use memoization to avoid recomputation
def fibonacci(n: int, memo: dict = None) -> int:
    if memo is None:
        memo = {}
    if n in memo:
        return memo[n]
    if n <= 1:
        return n
    memo[n] = fibonacci(n - 1, memo) + fibonacci(n - 2, memo)
    return memo[n]
""",
        """
# Step 1: Create a DP table with amount + 1 entries
# Step 2: Initialize dp[0] = 0, all others to infinity
# Step 3: For each coin, update dp values from coin value upward
def coin_change(coins: List[int], amount: int) -> int:
    dp = [float('inf')] * (amount + 1)
    dp[0] = 0
    for coin in coins:
        for x in range(coin, amount + 1):
            dp[x] = min(dp[x], dp[x - coin] + 1)
    return dp[amount] if dp[amount] != float('inf') else -1
""",
    ],
    "_shards_code_gold_cot": [
        # Gold: complex algorithms, multiple steps
        """
# Step 1: Handle edge case — empty list returns empty result
# Step 2: Sort intervals by start time to enable merging
# Step 3: Iterate through sorted intervals, merging overlapping ones
# Step 4: If current interval overlaps with last merged, extend the end
# Step 5: Otherwise, start a new merged interval
def merge_intervals(intervals: List[List[int]]) -> List[List[int]]:
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for current in intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:
            last[1] = max(last[1], current[1])
        else:
            merged.append(current)
    return merged
""",
        """
# Step 1: Build adjacency list from edges
# Step 2: Use BFS to explore from start node
# Step 3: Track visited nodes to avoid cycles
# Step 4: Return shortest path length when target is found
def shortest_path(edges: List[List[int]], start: int, target: int) -> int:
    from collections import defaultdict, deque
    graph = defaultdict(list)
    for u, v in edges:
        graph[u].append(v)
        graph[v].append(u)
    queue = deque([(start, 0)])
    visited = {start}
    while queue:
        node, dist = queue.popleft()
        if node == target:
            return dist
        for neighbor in graph[node]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))
    return -1
""",
    ],
}

SEQ_LEN = 2048

for dir_name, examples in COT_EXAMPLES.items():
    out_dir = BASE / dir_name
    out_dir.mkdir(exist_ok=True)
    
    all_tokens = []
    for i, example in enumerate(examples):
        # Add separator and the CoT code
        text = f"# CoT example {i+1}\n{example}\n\n"
        tokens = TOKENIZER.encode(text)
        all_tokens.extend(tokens)
        # Add end-of-sequence separator
        all_tokens.append(TOKENIZER.eos_token_id or 2)
    
    # Trim or pad to exact SEQ_LEN multiples
    n_sequences = len(all_tokens) // SEQ_LEN
    if n_sequences == 0:
        # Pad with eos tokens if too short
        all_tokens.extend([TOKENIZER.eos_token_id or 2] * (SEQ_LEN - len(all_tokens)))
        n_sequences = 1
    
    all_tokens = all_tokens[:n_sequences * SEQ_LEN]
    arr = np.array(all_tokens, dtype=np.uint16)
    
    out_file = out_dir / f"cot-{dir_name.split('_')[-2]}-00000.bin"
    arr.tofile(out_file)
    print(f"Created {out_file}: {len(arr)} tokens ({n_sequences} sequences)")

print("\nAll CoT shards created.")
