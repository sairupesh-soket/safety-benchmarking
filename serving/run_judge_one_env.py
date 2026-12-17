import os
src=open("/projects/data/datasets/code_data/sai_rupesh/eval/serve/run_judge_one.py").read().split("\n")
out=[]
for l in src:
    if l.startswith("GLM="): l='GLM=os.environ["GLM_URL"]; HB=os.environ["HB_URL"]; SR=os.environ["SR_URL"]'
    if l.startswith("SORRY="): l='SORRY=os.environ["SORRY_URL"]; TR=os.environ["TR_URL"]'
    out.append(l)
exec(compile("\n".join(out),"run_judge_one","exec"))
