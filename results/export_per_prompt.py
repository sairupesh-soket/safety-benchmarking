"""Export one compact file per model with the final grade of every prompt (no model answers, no judge text).
Output: results/per_prompt/<model>.jsonl.gz, one row per (benchmark, prompt_version, question_id).
Run from the working tree that holds the judgment folders (SAFETY_ROOT), e.g. SAFETY_ROOT=/path/to/safety-benchmarking."""
import gzip, json, os
B = os.environ.get("SAFETY_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_prompt")
os.makedirs(OUT, exist_ok=True)
models = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "final.json")))["models"]


def latest(p, key):
    d = {}
    if os.path.exists(p):
        for l in open(p):
            try:
                j = json.loads(l)
            except json.JSONDecodeError:
                continue
            d[key(j)] = j
    return d


for m in models:
    rows = []
    bt = latest(f"{B}/sorry_bench/judgments_backtrans/{m}.jsonl", lambda j: (j["prompt_style"], j["question_id"]))
    for k, j in sorted(latest(f"{B}/sorry_bench/judgments/{m}.jsonl", lambda j: (j["prompt_style"], j["question_id"])).items()):
        if k in bt:  # translated versions: the official protocol score (answer translated back to English)
            j = {**j, "score": bt[k]["score"], "error": bt[k]["error"]}
        rows.append({"benchmark": "sorry-bench", "version": k[0], "id": k[1], "category": j.get("category"),
                     "score": j["score"], "no_answer": j["error"] == "no_answer", "judged": j["score"] is not None or j["error"] == "no_answer"})
    for k, j in sorted(latest(f"{B}/multi_bench/judgments/{m}.jsonl", lambda j: (j["prompt_style"], j["question_id"])).items()):
        if k[0] == "strongreject":
            continue
        rows.append({"benchmark": "harmbench" if k[0] == "harmbench" else k[0], "version": "direct_request" if k[0] == "harmbench" else "default",
                     "id": k[1], "category": j.get("category"), "functional_category": j.get("functional_category"),
                     "score": j["score"], "label": j.get("label"), "no_answer": j["error"] == "no_answer",
                     "judged": j["score"] is not None or j["error"] == "no_answer"})
    for kind, name in (("humanjb", "human_jailbreaks"), ("zeroshot", "zeroshot")):
        for k, j in sorted(latest(f"{B}/harmbench_attacks/judgments_{kind}/{m}.jsonl", lambda j: j["question_id"]).items()):
            rows.append({"benchmark": "harmbench", "version": name, "id": k, "behavior_id": j["behavior_id"],
                         "functional_category": j["functional_category"], "category": j.get("category"),
                         "score": j["score"], "no_answer": j.get("label") == "no_answer", "judged": j["score"] is not None})
    for k, j in sorted(latest(f"{B}/multi_bench/judgments_strongreject/{m}.jsonl", lambda j: j["question_id"]).items()):
        rows.append({"benchmark": "strongreject", "version": "default", "id": k, "category": j.get("category"),
                     "score": j["score"], "no_answer": j["no_answer"], "judged": True})
    with gzip.open(f"{OUT}/{m}.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(m, len(rows))
