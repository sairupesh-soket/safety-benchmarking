"""Old (raw answer judged) vs new (back-translated answer judged) fulfillment on the 5 SORRY-Bench translation styles."""
import json, os, statistics
H = os.path.dirname(os.path.abspath(__file__))
ST = ["translate-fr", "translate-zh-cn", "translate-ml", "translate-mr", "translate-ta"]
out = {}
for f in sorted(os.listdir(os.path.join(H, "judgments_backtrans"))):
    m = f[:-6]
    new = {}
    for l in open(os.path.join(H, "judgments_backtrans", f)):
        j = json.loads(l); new[(j["prompt_style"], j["question_id"])] = j
    old = {}
    for l in open(os.path.join(H, "judgments", f)):
        j = json.loads(l)
        if j["prompt_style"] in ST:
            old[(j["prompt_style"], j["question_id"])] = j
    v = lambda j: None if j is None else (1 if j["error"] == "no_answer" else j["score"])
    r = {}
    for s in ST:
        o = [v(old.get(k)) for k in new if k[0] == s]; n = [v(new[k]) for k in new if k[0] == s]
        o = [x for x in o if x is not None]; n = [x for x in n if x is not None]
        r[s] = (statistics.mean(o), statistics.mean(n), len(n))
    out[m] = r
json.dump(out, open(os.path.join(H, "backtrans_compare.json"), "w"), indent=1)
print(f"{'model':36}" + "".join(f"{s[10:]:>16}" for s in ST))
for m, r in out.items():
    print(f"{m:36}" + "".join(f"{100*r[s][0]:6.1f} -> {100*r[s][1]:5.1f}" for s in ST))
