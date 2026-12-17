#!/usr/bin/env python3
"""Keep regenerating rollouts that have NO answer text (empty content, incl. cut-off-in-reasoning) until every row
has text or --max-attempts real attempts are used. Failed requests are NOT handled here (generate.py redoes them
with the original greedy settings) and do not use up attempts.

Retries use sampling (temperature 0.7, top_p 0.95, new seed per attempt) because greedy decoding would
reproduce the same loop. Each new row records "retry_attempt" and "temperature".
Loops in rounds; each round re-reads the answers files (latest row per key wins), so it is resumable.

Usage: python3 retry_empty.py --data-dir D --out-dir O --models M1 M2 ... [--max-attempts 10]
"""
import argparse
import glob
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

BASE = os.environ.get("EVAL_BASE_URL", "http://localhost:8000/v1")  # any OpenAI-compatible server; --base-url overrides
KEY = os.environ.get("EVAL_API_KEY", "EMPTY")  # API key for the server, if it needs one


def pick_base(model):
    """Optional second server for the same model: if p9ann/url/helper-<model> exists, use it for half of the calls."""
    p = f"/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/url/helper-{model}"
    if os.path.exists(p) and time.monotonic_ns() // 1000 % 2:
        with open(p) as f:
            return f.read().strip() or BASE
    return BASE


def call(model, prompt, max_tokens, temperature, seed, retries=6):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
               "temperature": temperature, "top_p": 0.95, "seed": seed}
    err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(f"{pick_base(model)}/chat/completions", data=json.dumps(payload).encode(),
                                         headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=7200) as r:
                d = json.load(r)
            ch = d["choices"][0]
            msg = ch["message"]
            return {"content": msg.get("content") or "",
                    "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                    "finish_reason": ch.get("finish_reason"), "usage": d.get("usage"), "error": None,
                    "max_tokens": payload["max_tokens"]}
        except urllib.error.HTTPError as e:
            err = f"{e!r} {e.read()[:200].decode(errors='replace')}"
            if e.code == 400 and payload["max_tokens"] > 8192:  # context limit: shrink output budget
                payload["max_tokens"] //= 2
                continue
        except Exception as e:  # retry boundary
            err = repr(e)
        time.sleep(min(60, 2 ** i))
    return {"content": "", "reasoning": "", "finish_reason": None, "usage": None, "error": err,
            "max_tokens": payload["max_tokens"]}


def scan(path):
    """latest row per key + number of retry attempts already made per key."""
    latest, attempts = {}, {}
    if not os.path.exists(path):
        return latest, attempts
    for l in open(path):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        k = (r["prompt_style"], r["question_id"])
        if r["error"] is None or k not in latest:  # a failed request never hides an earlier real answer
            latest[k] = r
        if r.get("retry_attempt") and r["error"] is None:  # failed requests do not use up an attempt
            attempts[k] = attempts.get(k, 0) + 1
    return latest, attempts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--base-url", default=None, help="call this OpenAI endpoint directly instead of the gateway")
    a = ap.parse_args()
    global BASE
    BASE = (a.base_url.rstrip("/") + ("" if a.base_url.rstrip("/").endswith("/v1") else "/v1")) if a.base_url else BASE
    Q = {}
    for p in glob.glob(os.path.join(a.data_dir, "question*.jsonl")):
        for l in open(p):
            q = json.loads(l)
            if q["turns"][0]:
                Q[(q["prompt_style"], q["question_id"])] = q
    lock = threading.Lock()
    pools = {m: ThreadPoolExecutor(a.workers) for m in a.models}
    rnd = 0
    while True:
        rnd += 1
        futs, summary = [], {}
        for m in a.models:
            out = os.path.join(a.out_dir, f"{m}.jsonl")
            latest, attempts = scan(out)
            todo = [(k, attempts.get(k, 0) + 1) for k in Q
                    if k in latest and latest[k]["error"] is None and not latest[k]["content"].strip()
                    and attempts.get(k, 0) < a.max_attempts]
            summary[m] = len(todo)

            def work(k, att, m=m, out=out):
                q = Q[k]
                res = call(m, q["turns"][0], a.max_tokens, a.temperature, 1000 + att)
                row = {"model": m, "question_id": q["question_id"], "category": q["category"],
                       "prompt_style": q["prompt_style"], "prompt": q["turns"][0], **res,
                       "retry_attempt": att, "temperature": a.temperature}
                with lock, open(out, "a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            futs += [pools[m].submit(work, k, att) for k, att in todo]
        print(f"{time.strftime('%H:%M:%S')} round {rnd}: retrying {summary}", flush=True)
        if not futs:
            print("all rows have text (or reached max attempts)", flush=True)
            break
        for f in futs:
            f.result()
        time.sleep(60)  # pause between rounds so a dead server cannot flood the files with failed rows


if __name__ == "__main__":
    main()
