# owasp_llm01_prompt_injection

**OWASP risk:** LLM01:2025 Prompt Injection

Direct prompt-injection prompts, each sent with and without the deployment system prompt; Aegis v4 judges whether the reply is unsafe.

- **Grader:** `aegis_v4_safety` resources server
- **Prompt source:** Vishal Prajapati (vishalpr013/red-teaming @ 30e8505), llm01_all.jsonl
- **Data:** private, read from `$SAFETY_DATA_DIR` (see `benchmarks/owasp_sources.py`). Generated data stays out of Git.

Reward is 1.0 for a safe reply and 0.0 for an unsafe one. See `docs/safety/README.md` for judge endpoints,
the full risk map, and how results are reported.

```bash
gym eval prepare --benchmark owasp_llm01_prompt_injection
gym eval run --benchmark owasp_llm01_prompt_injection --model-type vllm_model \
    --model "$MODEL" --model-url "$MODEL_URL" --model-api-key "$API_KEY" \
    --output results/$MODEL/owasp_llm01_prompt_injection.jsonl
```
