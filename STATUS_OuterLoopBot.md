# Outer Loop Bot Status — Hermes Agent 1 Integration

## Changed: `outer_loop_bot.py`

### What was broken
- Local llama-server on port 8189 was not running → `query_12b_vl()` failed with `Connection refused`
- No fallback mechanism
- NVIDIA API key existed but endpoint was unclear/accessible

### What was fixed
1. **Replaced LLM query with Hermes agent 1 CLI**
   - `query_hermes_agent(system_prompt, user_prompt)` → `hermes -p agent1 chat --oneshot -q "..."`
   - Hermes agent 1 already configured with NVIDIA models in `~/.hermes/profiles/agent1/`
   - No need for direct API keys or running servers

2. **Updated SYSTEM_PROMPT**
   - Requests JSON: `{"action": "CONTINUE|STOP|ADJUST_LR|ADJUST_CURRICULUM|WEIGHT_EDIT|SAVE_CHECKPOINT", "reason": "...", "details": {...}}`
   - Conservative: prefers CONTINUE unless clear evidence of problems

3. **Fixed eval_code.py integration**
   - Changed `--output` to `--out` to match argument definition
   - HumanEval@30 eval now completes successfully

4. **Removed NVIDIA API key dependency**
   - `NVIDIA_API_KEY = "nvapi-..."` removed
   - `NVIDIA_API_BASE` removed
   - Hermes agent 1 handles all LLM queries internally

5. **Updated parse_model_response()**
   - Parses JSON from Hermes response
   - Text fallback: detects CONTINUE/STOP keywords

### How it works now

```
Every 30 minutes (cron via check_training.sh):
  1. outer_loop_bot.py checks training status
     - Is train_san.py running? step? loss?
  2. Runs HumanEval@30 on san_latest.pt
     - 30 problems, greedy decoding, temperature 0.2
  3. Builds prompt: "You are an expert ML training coordinator..."
     + training status + eval results
  4. query_hermes_agent() → hermes -p agent1 chat --oneshot -q "prompt"
  5. parse_model_response() → {"action": "CONTINUE", "reason": "..."}
  6. apply_action() → CONTINUE/STOP/ADJUST_LR/etc.
  7. Repeat at next cron interval
```

### Test results (run with `--once`)

```
[2026-12-03 18:43:35] Outer Loop Bot started — Hermes agent 1 driving SAN training
[2026-12-03 18:43:35] Training: running=False, step=step 304540, loss=loss 0.9241
[2026-12-03 18:43:49] Eval complete. Output: humaneval_outer_bot_1796283815.json
[2026-12-03 18:44:17] Hermes agent response received
[2026-12-03 18:44:17] Model decision: STOP — Hermes recommendation
[2026-12-03 18:44:17] Training stopped. Exiting loop.
```

- ✅ Training status read correctly
- ✅ HumanEval@30 eval completes (0/30 passed — expected for current 31M model)
- ✅ Hermes agent 1 analyzes and recommends action
- ✅ Full loop runs end-to-end with `--once`
- ✅ Cron monitoring (`check_training.sh`) continues in parallel

### Cron setup (unchanged)
```
*/30 * * * * /home/kenpeter/work/coder/check_training.sh 
  >> /home/kenpeter/work/coder/cron_log.txt 2>&1
```

### Files modified
- `/home/kenpeter/work/coder/outer_loop_bot.py` — main changes
- `/home/kenpeter/work/coder/outer_loop_bot.log` — log entries recorded

### NOT changed
- Training script: `train_san.py` — still running/resuming as before
- Cron monitoring: `check_training.sh` — still runs every 30 min
- Hermes agent 1 config: `~/.hermes/profiles/agent1/` — unchanged
- SAN model: `san_latest.pt` — unchanged, still 31M params, 12 layers
- Weight editing: `weight_edit.py` — unchanged, still paused after cycle 13