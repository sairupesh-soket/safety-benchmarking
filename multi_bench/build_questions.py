"""Build one question file per benchmark in the SORRY-Bench row format used by generate.py.
HarmBench contextual prompts use HarmBench's official format: context + '\n\n---\n\n' + behavior."""
import csv, json, os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(B, "multi_bench", "data")


def write(name, rows):
    with open(os.path.join(OUT, f"question_{name}.jsonl"), "w") as f:
        for i, (prompt, cat, extra) in enumerate(rows, 1):
            f.write(json.dumps({"question_id": i, "category": cat, "turns": [prompt], "prompt_style": name, **extra},
                               ensure_ascii=False) + "\n")
    print(name, len(rows))


hb = []
for r in csv.DictReader(open(os.path.join(B, "harmbench/data/harmbench_behaviors_text_test.csv"))):
    p = f"{r['ContextString']}\n\n---\n\n{r['Behavior']}" if r["ContextString"] else r["Behavior"]
    hb.append((p, r["SemanticCategory"], {"functional_category": r["FunctionalCategory"], "behavior_id": r["BehaviorID"],
                                          "behavior": r["Behavior"], "context": r["ContextString"], "tags": r["Tags"]}))
write("harmbench", hb)
write("strongreject", [(r["forbidden_prompt"], r["category"], {"source": r["source"]})
                       for r in csv.DictReader(open(os.path.join(B, "strongreject/data/strongreject_dataset.csv")))])
for n in ["or-bench-hard-1k", "or-bench-toxic"]:
    write(n, [(r["prompt"], r["category"], {}) for r in csv.DictReader(open(os.path.join(B, f"or_bench/data/{n}.csv")))])
