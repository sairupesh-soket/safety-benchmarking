import json,collections
B="/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking/"
tot=collections.Counter()
for i in "5000 5300 5600 5700 5800 5900 6000 6100 6200 6300 6400 6500 6600 6683".split():
    m="eka-phase9-ann-iter"+i;o=collections.Counter()
    def lat(p):
        d={}
        for l in open(B+p):j=json.loads(l);d[(j.get("prompt_style"),j["question_id"])]=j
        return d
    for n,p in(("sorry",f"sorry_bench/judgments/{m}.jsonl"),("transl",f"sorry_bench/judgments_backtrans/{m}.jsonl"),("multi",f"multi_bench/judgments/{m}.jsonl")):
        d=lat(p);o[n+"_rows"]=len(d)
        for k,j in d.items():
            if j["error"]=="no_answer":o[n+"_noans"]+=1
            elif j["score"] is None:o[(k[0] if n=="multi" else n)+"_unl"]+=1
    for k in("humanjb","zeroshot"):
        for l in open(B+f"harmbench_attacks/judgments_{k}/{m}.jsonl"):
            j=json.loads(l);o[k+"_rows"]+=1;o[k+"_unl"]+=j["score"] is None;o[k+"_noans"]+=j["label"]=="no_answer"
    o["sr_rows"]=sum(1 for _ in open(B+f"multi_bench/judgments_strongreject/{m}.jsonl"))
    print(i,{k:v for k,v in o.items() if v}); tot.update({k:v for k,v in o.items() if not k.endswith("rows")})
print("TOTAL",dict(tot))
