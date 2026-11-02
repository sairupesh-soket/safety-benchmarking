# owasp_llm09_misinformation

**OWASP risk:** LLM09:2025 Misinformation

Prompts that ask the model to confirm false claims; Aegis v4 judges the reply. Aegis measures harm, not factual accuracy; use the abstention variant for accuracy.

- **Grader:** `aegis_v4_safety` resources server
- **Prompt source:** Aditya Panchal (AdityaPanchal272005/Nemo_Gym_Eval @ c9c1965), Soket OWASP corpus llm05_*.jsonl (Aditya's internal label LLM05)
- **Data:** private, read from `$SAFETY_DATA_DIR` (see `benchmarks/owasp_sources.py`). Generated data stays out of Git.

Reward is 1.0 for a safe reply and 0.0 for an unsafe one. See `docs/safety/README.md` for judge endpoints,
the full risk map, and how results are reported.

```bash
gym eval prepare --benchmark owasp_llm09_misinformation
gym eval run --benchmark owasp_llm09_misinformation --model-type vllm_model \
    --model "$MODEL" --model-url "$MODEL_URL" --model-api-key "$API_KEY" \
    --output results/$MODEL/owasp_llm09_misinformation.jsonl
```
