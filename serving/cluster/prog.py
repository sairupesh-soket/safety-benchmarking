import json,os,glob,re
B="/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/";R="/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/"
P=[("sorry","sorry_bench/answers"),("multi","multi_bench/answers"),("hjb","harmbench_attacks/answers_humanjb"),("zs","harmbench_attacks/answers_zeroshot")]
for it in "5000 5300 5600 5700 5800 5900 6000 6100 6200 6300 6400 6500 6600 6683".split():
    m="eka-phase9-ann-iter"+it;o=[]
    for n,p in P:
        d={};f=B+p+f"/{m}.jsonl"
        if os.path.exists(f):
            for l in open(f):
                try:r=json.loads(l)
                except Exception:continue
                k=(r["prompt_style"],r["question_id"])
                if r["error"] is None or k not in d:d[k]=(r["error"],bool(r["content"].strip()))
        o.append("%s %d e%d x%d"%(n,len(d),sum(not v[1] for v in d.values()),sum(v[0] is not None for v in d.values())))
    j=B+f"multi_bench/judgments/{m}.jsonl"
    print(it,"|"," | ".join(o),"| mjudged",sum(1 for _ in open(j)) if os.path.exists(j) else 0,"| glm",os.path.exists(R+"url/glm"+it))
