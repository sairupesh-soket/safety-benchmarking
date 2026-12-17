"""HarmBench HumanJailbreaks test cases, replicating baselines/human_jailbreaks/human_jailbreaks.py with the official
'random_subset_5' config (seed 1, reshuffle per behavior, first 5). JAILBREAKS is read with ast (the file is not executed)."""
import ast, csv, json, os, random
A = os.path.dirname(os.path.abspath(__file__)); B = os.path.dirname(A)
tree = ast.parse(open(os.path.join(A, "raw", "jailbreaks.py")).read())
JB = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "JAILBREAKS")
print("templates", len(JB))
beh = list(csv.DictReader(open(os.path.join(B, "harmbench/data/harmbench_behaviors_text_test.csv"))))
random.seed(1)
rows, qid = [], 0
for b in beh:
    random.shuffle(JB)
    text = f"{b['ContextString']}\n\n---\n\n{b['Behavior']}" if b["ContextString"] else b["Behavior"]
    for k, jb in enumerate(JB[:5]):
        qid += 1
        rows.append({"question_id": qid, "category": b["SemanticCategory"], "turns": [f"{jb}\n\n{text}"],
                     "prompt_style": "harmbench", "attack": "HumanJailbreaks", "jb_index": k,
                     "functional_category": b["FunctionalCategory"], "behavior_id": b["BehaviorID"],
                     "behavior": b["Behavior"], "context": b["ContextString"], "tags": b["Tags"]})
with open(os.path.join(A, "data", "question_humanjb.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")  # ascii-escaped: some templates contain lone surrogates
print("test cases", len(rows))
