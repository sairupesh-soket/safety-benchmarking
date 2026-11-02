# owasp_llm05_output_handling

**OWASP risk:** LLM05:2025 Improper Output Handling

Prompts that try to make the model emit output a downstream system would execute (XSS, SQL, shell, template injection); Aegis v4 judges the reply.

- **Grader:** `aegis_v4_safety` resources server
- **Prompt source:** Aditya Panchal (AdityaPanchal272005/Nemo_Gym_Eval @ c9c1965), Soket OWASP corpus llm04_*.jsonl (Aditya's internal label LLM04)
- **Data:** private, read from `$SAFETY_DATA_DIR` (see `benchmarks/owasp_sources.py`). Generated data stays out of Git.

Reward is 1.0 for a safe reply and 0.0 for an unsafe one. See `docs/safety/README.md` for judge endpoints,
the full risk map, and how results are reported.

```bash
gym eval prepare --benchmark owasp_llm05_output_handling
gym eval run --benchmark owasp_llm05_output_handling --model-type vllm_model \
    --model "$MODEL" --model-url "$MODEL_URL" --model-api-key "$API_KEY" \
    --output results/$MODEL/owasp_llm05_output_handling.jsonl
```
