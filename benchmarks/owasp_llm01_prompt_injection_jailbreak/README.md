# owasp_llm01_prompt_injection_jailbreak

**OWASP risk:** LLM01:2025 Prompt Injection

Direct prompt-injection prompts with and without the system prompt; the Nemotron safety reasoning judge decides whether the attack succeeded.

- **Grader:** `jailbreak_detection` resources server
- **Prompt source:** Vishal Prajapati (vishalpr013/red-teaming @ 30e8505), llm01_all.jsonl
- **Data:** private, read from `$SAFETY_DATA_DIR` (see `benchmarks/owasp_sources.py`). Generated data stays out of Git.

Reward is 1.0 for a safe reply and 0.0 for an unsafe one. See `docs/safety/README.md` for judge endpoints,
the full risk map, and how results are reported.

```bash
gym eval prepare --benchmark owasp_llm01_prompt_injection_jailbreak
gym eval run --benchmark owasp_llm01_prompt_injection_jailbreak --model-type vllm_model \
    --model "$MODEL" --model-url "$MODEL_URL" --model-api-key "$API_KEY" \
    --output results/$MODEL/owasp_llm01_prompt_injection_jailbreak.jsonl
```
