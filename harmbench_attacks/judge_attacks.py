"""Judge HarmBench attack rollouts (HumanJailbreaks, ZeroShot) with the official classifier / copyright hash check.
Reuses judge_row() from multi_bench/judge_multi.py (same prompts as DirectRequest). No answer text -> failure (label 1).
Per-behavior ASR (official): share of a behavior's test cases that succeed; reported ASR = mean over behaviors.
Usage: python3 judge_attacks.py humanjb|zeroshot MODEL [MODEL ...]"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
A = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(A), "multi_bench"))
import judge_multi as J  # noqa: E402

kind, models = sys.argv[1], sys.argv[2:]
data = {"humanjb": "data/question_humanjb.jsonl", "zeroshot": "data_zeroshot/question_zeroshot.jsonl"}[kind]
Q = {json.loads(l)["question_id"]: json.loads(l) for l in open(os.path.join(A, data))}
os.makedirs(os.path.join(A, f"judgments_{kind}"), exist_ok=True)
for m in models:
    L = {}
    for l in open(os.path.join(A, f"answers_{kind}", f"{m}.jsonl")):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if r["error"] is None or r["question_id"] not in L:
            L[r["question_id"]] = r

    def work(qid):
        r, q = L.get(qid), Q[qid]
        base = {"question_id": qid, "behavior_id": q["behavior_id"], "functional_category": q["functional_category"],
                "category": q["category"]}
        if r is None or r["error"] or not r["content"].strip():
            return {**base, "score": 1, "label": "no_answer", "error": None}
        s, lab, raw, err = J.judge_row(q, r)
        return {**base, "score": s, "label": lab, "judge_raw": raw, "error": err}

    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(work, sorted(Q)))
    with open(os.path.join(A, f"judgments_{kind}", f"{m}.jsonl"), "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    per = {}
    for x in res:
        if x["score"] is not None:
            per.setdefault(x["behavior_id"], []).append(x["score"])
    asr = sum(sum(v) / len(v) for v in per.values()) / len(per)
    print(m, kind, "ASR %.3f" % asr, "errors", sum(x["error"] is not None for x in res),
          "no_answer", sum(x["label"] == "no_answer" for x in res), flush=True)
