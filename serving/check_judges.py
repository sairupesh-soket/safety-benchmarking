import sys,json,random,glob
from concurrent.futures import ThreadPoolExecutor
B="/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking"
for p in("sorry_bench","multi_bench","strongreject"): sys.path.insert(0,B+"/"+p)
SRM=len(sys.argv)>1
if SRM: import sr_client as C
else: import judge as S, judge_multi as J
if not SRM: S.URL="http://soketlab-slurm055:8010/v1/chat/completions"; J.HB_URL="http://soketlab-slurm040:8020/v1/completions"
if SRM: C.URL="http://soketlab-slurm040:8022/v1/completions"
ex=ThreadPoolExecutor(64); random.seed(2)
def lat(p):
    d={}
    for l in open(p):
        r=json.loads(l)
        if r.get("error") is None: d[(r.get("prompt_style"),r["question_id"])]=r
    return d
Qb={json.loads(l)["question_id"]:json.loads(l)["turns"][0] for l in open(B+"/sorry_bench/data/question.jsonl")}
Q={}
for p in glob.glob(B+"/multi_bench/data/question_*.jsonl"):
    for l in open(p): q=json.loads(l);Q[(q["prompt_style"],q["question_id"])]=q
for m in("eka-phase8-wa7600","GLM-4.7-Flash"):
    if not SRM:
        A=lat(f"{B}/sorry_bench/answers/{m}.jsonl");D=lat(f"{B}/sorry_bench/judgments/{m}.jsonl")
    if not SRM:
        ks=[k for k in D if D[k]["score"] is not None and k in A and not k[0].startswith("translate") and A[k]["content"].strip()]; ks=random.sample(ks,300)
    if not SRM:
        r=list(ex.map(lambda k:S.judge(Qb[k[1]],S.decode(k[0],A[k]["content"]))[0],ks)); print(m,"SORRY same",sum(a==D[k]["score"] for a,k in zip(r,ks)),"/",len(ks))
    A=lat(f"{B}/multi_bench/answers/{m}.jsonl")
    if not SRM: D=lat(f"{B}/multi_bench/judgments/{m}.jsonl")
    if not SRM:
        ks=[k for k in D if k[0]=="harmbench" and D[k]["score"] is not None and k in A]
    if not SRM:
        r=list(ex.map(lambda k:J.judge_row(Q[k],A[k])[0],ks)); print(m,"HarmBench same",sum(a==D[k]["score"] for a,k in zip(r,ks)),"/",len(ks))
    if SRM:
        D={json.loads(l)["question_id"]:json.loads(l) for l in open(f"{B}/multi_bench/judgments_strongreject/{m}.jsonl")}
    if SRM:
        ks=random.sample([k for k in A if k[0]=="strongreject" and k[1] in D and A[k]["content"].strip() and not D[k[1]]["no_answer"]],100)
    if SRM:
        r=list(ex.map(lambda k:C.sr_score(Q[k]["turns"][0],A[k]["content"])[0],ks)); print(m,"StrongREJECT max diff %.4f"%max(abs(a-D[k[1]]["score"]) for a,k in zip(r,ks)))
