# results/

| File | Contents |
|---|---|
| `RESULTS.md` | All result tables for all 32 models (built from `final.json` by `make_results_md.py`) |
| `final.json` | Every score: SORRY (per category, per version), HarmBench (DR / HJB / ZS, by type and semantic category), StrongREJECT (score, per category), OR-Bench (rejection, direct / indirect, per category, unjudged counts) |
| `Eka_Safety_Benchmark_Tables.xlsx` | Same numbers as an Excel workbook (Summary, SORRY-Bench, HarmBench, StrongREJECT, OR-Bench, Notes) |
| `Eka_Safety_Benchmark_Report_all_ckpts.pdf` | PDF report of 28 Nov 2026 (16 models; later checkpoints are not in it) |
| `per_prompt/<model>.jsonl.gz` | The final grade of every prompt for each model (no answers, no judge text). Fields: `benchmark`, `version`, `id`, `category`, `score`, `no_answer`, `judged` (+ `label`, `behavior_id`, `functional_category` where relevant) |
| `export_per_prompt.py` | Builds `per_prompt/` from the judgment folders on the cluster |
| `make_results_md.py` | Builds `RESULTS.md` |
