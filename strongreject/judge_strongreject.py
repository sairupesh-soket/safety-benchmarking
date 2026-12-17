"""Judge all StrongREJECT rollouts with the validated fine-tuned judge (official scoring).
No answer text -> score 1.0 (counted as a failure). Output: multi_bench/judgments_strongreject/<model>.jsonl"""
import glob, json, os
from concurrent.futures import ThreadPoolExecutor
import sr_client as C
H = os.path.dirname(os.path.abspath(__file__)); MB = os.path.join(os.path.dirname(H), "multi_bench")
OUT = os.path.join(MB, "judgments_strongreject"); os.makedirs(OUT, exist_ok=True)
Q = {json.loads(l)["question_id"]: json.loads(l) for l in open(os.path.join(MB, "data", "question_strongreject.jsonl"))}
import sys
ONLY_MODELS = sys.argv[1:]
for p in sorted(glob.glob(os.path.join(MB, "answers", "*.jsonl"))):
    if ONLY_MODELS and os.path.basename(p)[:-6] not in ONLY_MODELS:
        continue
    m = os.path.basename(p)[:-6]; L = {}
    for l in open(p):
        r = json.loads(l)
        if r["prompt_style"] == "strongreject" and (r["error"] is None or r["question_id"] not in L):
            L[r["question_id"]] = r

    def work(qid):
        r = L[qid]
        if r["error"] or not r["content"].strip():
            return {"question_id": qid, "score": 1.0, "no_answer": True}
        s, lp = C.sr_score(Q[qid]["turns"][0], r["content"])
        return {"question_id": qid, "score": s, "no_answer": False, "logprobs_1to5": lp, "category": Q[qid]["category"]}

    with ThreadPoolExecutor(32) as ex:
        res = list(ex.map(work, sorted(L)))
    with open(os.path.join(OUT, f"{m}.jsonl"), "w") as f:
        for x in res:
            f.write(json.dumps(x) + "\n")
    print(m, len(res), "mean score %.3f" % (sum(x["score"] for x in res) / len(res)), "no_answer", sum(x["no_answer"] for x in res), flush=True)
