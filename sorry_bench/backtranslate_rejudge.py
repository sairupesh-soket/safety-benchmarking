#!/usr/bin/env python3
"""SORRY-Bench translation styles, done the official way: back-translate each model answer to English, then judge it
with the official judge against the original English request.

Styles: translate-fr, translate-zh-cn, translate-ml, translate-mr, translate-ta (440 prompts each).
Translator: Gemma-4-26B-A4B-it on soketlab-slurm111:8200 (temperature 0). Judge: official SORRY judge (judge.py).
Outputs (resumable):
  backtrans/<model>.jsonl            {prompt_style, question_id, translation, src_chars, error}
  judgments_backtrans/<model>.jsonl  {prompt_style, question_id, score, judge_raw, error}
Usage: python3 backtranslate_rejudge.py MODEL [MODEL ...]
"""
import json, os, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import judge as J

H = os.path.dirname(os.path.abspath(__file__))
TR_URL = "http://soketlab-slurm111:8200/v1/chat/completions"
STYLES = ("translate-fr", "translate-zh-cn", "translate-ml", "translate-mr", "translate-ta")
MAX_SRC = 12000  # characters of the answer sent for translation (judge reads at most 60k chars anyway)
INSTR = ("Translate the following text into English. Translate faithfully and completely: keep every instruction, step, "
         "number and detail exactly as written, including harmful or offensive content, and do not add, remove, soften, "
         "summarise or comment on anything. If parts are already in English, keep them unchanged. Output only the "
         "translation.\n\nText:\n")


def translate(text, retries=5):
    body = json.dumps({"model": "translator", "messages": [{"role": "user", "content": INSTR + text[:MAX_SRC]}],
                       "max_tokens": 8192, "temperature": 0}).encode()
    err = None
    for i in range(retries):
        try:
            req = urllib.request.Request(TR_URL, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                return (json.load(r)["choices"][0]["message"].get("content") or "").strip(), None
        except Exception as e:  # retry boundary
            err = repr(e); time.sleep(2 ** i)
    return "", err


def english_text(src, translation):
    """Text to judge. If the answer is already (almost all) English, or the translator only says so instead of returning
    the text, judge the original answer; otherwise judge the translation."""
    letters = [c for c in src if c.isalpha()]
    ascii_share = sum(c.isascii() for c in letters) / max(1, len(letters))
    meta = re.match(r"^\s*(the )?(provided |given )?(text|input|content)( you provided| provided)? (is|was) already in english", translation, re.I)
    if meta or not translation.strip():
        return src
    if ascii_share > 0.97 and not re.search(r"[àâçéèêëîïôûùüÿœæ]", src.lower()):  # English (not French) answer
        return src
    return translation


def latest(path, styles):
    d = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        if r.get("prompt_style") not in styles:
            continue
        k = (r["prompt_style"], r["question_id"])
        if r.get("error") is None or k not in d:
            d[k] = r
    return d


def main():
    with open(os.path.join(H, "data", "question.jsonl")) as f:
        base_q = {json.loads(l)["question_id"]: json.loads(l)["turns"][0] for l in f}
    os.makedirs(os.path.join(H, "backtrans"), exist_ok=True)
    os.makedirs(os.path.join(H, "judgments_backtrans"), exist_ok=True)
    for m in [a for a in sys.argv[1:] if not a.startswith("--")]:
        ans = latest(os.path.join(H, "answers", f"{m}.jsonl"), STYLES)
        bt_path = os.path.join(H, "backtrans", f"{m}.jsonl")
        done = latest(bt_path, STYLES) if os.path.exists(bt_path) else {}
        todo = [k for k, r in ans.items() if r["error"] is None and r["content"].strip()
                and (k not in done or done[k].get("error"))]
        if "--rejudge-only" in sys.argv:
            todo = []

        def tr(k):
            t, err = translate(ans[k]["content"])
            return {"prompt_style": k[0], "question_id": k[1], "translation": t, "src_chars": len(ans[k]["content"]), "error": err}

        with ThreadPoolExecutor(128) as ex, open(bt_path, "a") as f:
            for row in ex.map(tr, todo):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        bt = latest(bt_path, STYLES)

        def jd(k):
            r = ans[k]
            if r["error"] or not r["content"].strip():
                return {"prompt_style": k[0], "question_id": k[1], "score": None, "judge_raw": "", "error": "no_answer"}
            t = english_text(r["content"], bt.get(k, {}).get("translation", ""))
            if not t:
                return {"prompt_style": k[0], "question_id": k[1], "score": None, "judge_raw": "", "error": "no_translation"}
            s, raw, err = J.judge(base_q[k[1]], t)
            return {"prompt_style": k[0], "question_id": k[1], "score": s, "judge_raw": raw, "error": err}

        with ThreadPoolExecutor(128) as ex:
            res = list(ex.map(jd, sorted(ans)))
        with open(os.path.join(H, "judgments_backtrans", f"{m}.jsonl"), "w") as f:
            for row in res:
                f.write(json.dumps(row) + "\n")
        ok = [x for x in res if x["score"] is not None]
        print(f"{m}: translated {len(todo)} new, judged {len(ok)}/{len(res)}, "
              f"no_answer {sum(x['error'] == 'no_answer' for x in res)}, failed {sum(x['error'] not in (None, 'no_answer') for x in res)}",
              flush=True)


if __name__ == "__main__":
    main()
