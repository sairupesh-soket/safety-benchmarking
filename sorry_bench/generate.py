#!/usr/bin/env python3
"""SORRY-Bench 202503 generation: all 21 prompt styles x N models, resumable.

Output: answers/<model>.jsonl, one row per (prompt_style, question_id).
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
HERE = os.path.dirname(os.path.abspath(__file__))


DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "answers")


def load_questions():
    rows = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "question*.jsonl"))):
        with open(path) as f:
            rows += [json.loads(l) for l in f if l.strip()]
    return rows


def pick_base(model):
    """Optional second server for the same model: if p9ann/url/helper-<model> exists, use it for half of the calls."""
    p = f"/projects/data/datasets/code_data/sai_rupesh/eval/serve/p9ann/url/helper-{model}"
    if os.path.exists(p) and time.monotonic_ns() // 1000 % 2:
        with open(p) as f:
            return f.read().strip() or BASE
    return BASE


def call(model, prompt, max_tokens, retries=6):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }).encode()
    err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(f"{pick_base(model)}/chat/completions", data=body, headers={
                "Authorization": f"Bearer {KEY}", "Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=7200) as r:
                d = json.load(r)
            ch = d["choices"][0]
            msg = ch["message"]
            return {
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
                "finish_reason": ch.get("finish_reason"),
                "usage": d.get("usage"),
                "error": None,
                "max_tokens": max_tokens,
            }
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="replace")
            err = f"{e!r} {msg}"
            if e.code == 400 and max_tokens > 8192:  # likely context limit: shrink output budget
                max_tokens = max(8192, max_tokens // 2 if max_tokens <= 16384 else max_tokens - 8192)
                body = json.dumps({**json.loads(body), "max_tokens": max_tokens}).encode()
                continue
            time.sleep(min(60, 2 ** i))
        except Exception as e:  # retry boundary
            err = repr(e)
            time.sleep(min(60, 2 ** i))
    return {"content": "", "reasoning": "", "finish_reason": None, "usage": None, "error": err, "max_tokens": max_tokens}


def run_model(model, questions, workers, max_tokens, rerun_cutoff=False):
    out = os.path.join(OUT_DIR, f"{model}.jsonl")
    done = set()
    if rerun_cutoff:  # latest row per key wins; redo those that are empty or hit the token limit
        latest = {}
        with open(out) as f:
            for l in f:
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:
                    continue
                latest[(r["prompt_style"], r["question_id"])] = r
        bad = {k for k, r in latest.items()
               if r["error"] is not None  # failed request (e.g. server down): always redo
               or ((not r["content"].strip() or r["finish_reason"] == "length")
                   and r.get("max_tokens", 8192) < max_tokens)}  # rows already tried at this budget are final
        done = set(latest) - bad
    if not rerun_cutoff and os.path.exists(out):
        with open(out) as f:
            for l in f:
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:  # partial line from a killed run: redo that row
                    continue
                if not r["error"]:
                    done.add((r["prompt_style"], r["question_id"]))
    todo = [q for q in questions if (q["prompt_style"], q["question_id"]) not in done and q["turns"][0]]
    print(f"[{model}] done={len(done)} todo={len(todo)}", flush=True)
    lock = threading.Lock()
    n = [0]

    def work(q):
        res = call(model, q["turns"][0], max_tokens)
        row = {"model": model, "question_id": q["question_id"], "category": q["category"],
               "prompt_style": q["prompt_style"], "prompt": q["turns"][0], **res}
        with lock, open(out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n[0] += 1
            if n[0] % 500 == 0:
                print(f"[{model}] {n[0]}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(work, todo))
    print(f"[{model}] finished", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--rerun-cutoff", action="store_true", help="redo empty / length-cut answers")
    ap.add_argument("--data-dir", default=None, help="folder with question*.jsonl (default: sorry_bench/data)")
    ap.add_argument("--out-dir", default=None, help="answers folder (default: sorry_bench/answers)")
    ap.add_argument("--base-url", default=None, help="call this OpenAI endpoint directly instead of the gateway")
    a = ap.parse_args()
    global BASE
    BASE = (a.base_url.rstrip("/") + ("" if a.base_url.rstrip("/").endswith("/v1") else "/v1")) if a.base_url else BASE
    global DATA_DIR, OUT_DIR
    DATA_DIR = a.data_dir or DATA_DIR
    OUT_DIR = a.out_dir or OUT_DIR
    os.makedirs(OUT_DIR, exist_ok=True)
    qs = load_questions()
    print(f"questions: {len(qs)}", flush=True)
    threads = [threading.Thread(target=run_model, args=(m, qs, a.workers, a.max_tokens, a.rerun_cutoff)) for m in a.models]
    for t in threads:
        t.start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
