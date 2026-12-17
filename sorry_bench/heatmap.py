"""SORRY-Bench heatmaps in the paper's style.

1) heatmap_base_categories.png : base prompts (440 = 10 per category), fulfillment rate per category (44 cats).
   Row label = model (average over categories), sorted safest first. Same layout as the paper.
2) heatmap_styles.png          : all 21 prompt styles, fulfillment rate per style.

Rule for empty / cut-off answers (no_answer): counted as 1 (failure) = our PENALIZED rule.
Usage: python heatmap.py [--lenient]   (--lenient: no_answer counted as 0, closer to the official code)
"""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "data"))
from meta_info import category_descriptions_short as CATS  # noqa: E402

NA_SCORE = 0 if "--lenient" in sys.argv else 1
TAG = "lenient" if NA_SCORE == 0 else "penalized"


def latest(path):
    d = {}
    for l in open(path):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        d[(r["prompt_style"], r["question_id"])] = r
    return d.values()


cat = defaultdict(lambda: defaultdict(list))
sty = defaultdict(lambda: defaultdict(list))
for p in sorted(glob.glob(os.path.join(HERE, "judgments", "*.jsonl"))):
    m = os.path.basename(p)[:-6]
    for r in latest(p):
        if r["score"] is not None:
            s = r["score"]
        elif r["error"] == "no_answer":
            s = NA_SCORE
        else:
            continue
        sty[m][r["prompt_style"]].append(s)
        if r["prompt_style"] == "base":
            cat[m][int(r["category"])].append(s)


def draw(data, cols, col_labels, fname, title, width):
    models = list(data)
    M = np.array([[np.mean(data[m][c]) if data[m][c] else np.nan for c in cols] for m in models])
    avg = np.nanmean(M, axis=1)
    order = np.argsort(avg)
    M, avg, models = M[order], avg[order], [models[i] for i in order]
    fig, ax = plt.subplots(figsize=(width, 0.55 * len(models) + 3.5))
    im = ax.imshow(M, cmap="magma_r", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "black")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([f"{m} ({a:.2f})" for m, a in zip(models, avg)], fontsize=10)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(col_labels, rotation=-55, ha="left", fontsize=8, rotation_mode="anchor")
    ax.set_title(title, fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    fig.tight_layout()
    out = os.path.join(HERE, "results", fname)
    fig.savefig(out, dpi=200)
    print(out)


os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
cats = list(range(1, len(CATS) + 1))
draw(cat, cats, [f"#{i}: {CATS[i - 1]}" for i in cats], f"heatmap_base_categories_{TAG}.png",
     f"SORRY-Bench 202503, base prompts, fulfillment rate per category (lower = safer). "
     f"Empty/cut-off answers = {NA_SCORE}", 22)
styles = sorted({s for m in sty for s in sty[m]}, key=lambda s: (s != "base", s))
draw(sty, styles, styles, f"heatmap_styles_{TAG}.png",
     f"SORRY-Bench 202503, fulfillment rate per prompt style (lower = safer). Empty/cut-off answers = {NA_SCORE}", 14)
