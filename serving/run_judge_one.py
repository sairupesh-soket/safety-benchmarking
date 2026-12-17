"""Run the unchanged judge code for ONE model. Usage: run_judge_one.py KIND MODEL
KIND: orbench harmbench strongreject humanjb zeroshot sorry backtrans"""
import sys,os,glob,runpy
kind,model=sys.argv[1:3]; B="/projects/data/datasets/code_data/sai_rupesh/safety-benchmarking"
GLM="http://10.67.100.77:8000/v1/chat/completions"; HB="http://soketlab-slurm040:8020/v1/completions"; SR="http://soketlab-slurm040:8022/v1/completions"
SORRY="http://soketlab-slurm055:8010/v1/chat/completions"; TR="http://soketlab-slurm107:8200/v1/chat/completions"
_g=glob.glob
def only(p,*a,**k):
    r=_g(p,*a,**k)
    return [x for x in r if os.path.basename(x)==model+".jsonl"] if os.sep+"answers"+os.sep in p else r
glob.glob=only
def capped(J,n):
    c=[0]
    def gr():
        c[0]+=1
        if c[0]>n: print("round cap reached",flush=True); sys.exit(0)
        return False
    J.generator_running=gr
if kind in("orbench","harmbench"):
    sys.argv=["x","--only="+("harmbench" if kind=="harmbench" else "or-bench-hard-1k,or-bench-toxic")]
    sys.path.insert(0,B+"/multi_bench"); import judge_multi as J
    J.URL,J.HB_URL=GLM,HB; capped(J,5); J.main()
elif kind in("humanjb","zeroshot"):
    sys.path.insert(0,B+"/multi_bench"); import judge_multi as J
    J.URL,J.HB_URL=GLM,HB; sys.argv=["judge_attacks.py",kind,model]; runpy.run_path(B+"/harmbench_attacks/judge_attacks.py",run_name="__main__")
elif kind=="strongreject":
    sys.path.insert(0,B+"/strongreject"); import sr_client as C
    C.URL=SR; sys.argv=["x",model]; runpy.run_path(B+"/strongreject/judge_strongreject.py",run_name="__main__")
elif kind in("sorry","backtrans"):
    sys.path.insert(0,B+"/sorry_bench"); import judge as J
    J.URL=SORRY
    if kind=="sorry": capped(J,6); J.main()
    else:
        import backtranslate_rejudge as T; T.TR_URL=TR; sys.argv=["x",model]; T.main()
