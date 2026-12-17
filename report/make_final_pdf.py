"""Final safety report (eka-iter3700 + 9 open models): figures with matplotlib, layout with reportlab.
Input report/final.json (extract_final.py). Output report/Eka_Safety_Benchmark_Report.pdf"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether, NextPageTemplate, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)

H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(H, "final.json")))
M, CATS = D["models"], D["categories"]
S, HB, SR, OR = D["sorry"], D["harmbench"], D["strongreject"], D["orbench"]
EKA = "eka-iter3700"                       # main checkpoint (first evaluated)
EKAS = [m for m in M if m.startswith("eka")]  # all Eka checkpoints
OTH = [m for m in M if not m.startswith("eka")]  # the 9 open models
BEST = min(EKAS, key=lambda m: S[m]["score"])   # best (safest) Eka checkpoint
_pal = ["#c0392b", "#7d3c98", "#d35400", "#b8860b", "#c2185b", "#6d4c41"]  # red, purple, orange, gold, magenta, brown
EKA_COL = {m: ("#1e8449" if m == BEST else _pal[i]) for i, m in enumerate([x for x in EKAS if x != BEST])}
EKA_COL[BEST] = "#1e8449"                         # green = best Eka checkpoint
BLUE, RED, GREEN, AMBER, GREY, INK = "#1f5f8b", "#b23a2e", "#2c7a5b", "#b7791f", "#8a939b", "#1d2126"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 220})
FIG = os.path.join(H, "fig_final"); os.makedirs(FIG, exist_ok=True)
col = lambda m: EKA_COL[m] if m.startswith("eka") else BLUE


def paint(t):
    """colour an axis label by model: each Eka checkpoint its own colour (bold), best one marked with a star."""
    name = t.get_text().split(" (")[0].replace(" ★", "")
    if name in EKA_COL:
        t.set_color(EKA_COL[name]); t.set_fontweight("bold")


def save(n):
    p = os.path.join(FIG, n); plt.savefig(p, bbox_inches="tight"); plt.close(); return p


def ranked_bars(vals, title, xlabel, fname, xmax=None, fmt="{:.2f}", lower_better=True):
    ms = sorted(vals, key=lambda m: vals[m], reverse=not lower_better)
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.barh(range(len(ms)), [vals[m] for m in ms], color=[col(m) for m in ms], height=0.62)
    for i, m in enumerate(ms):
        ax.text(vals[m] + (xmax or max(vals.values())) * 0.01, i, fmt.format(vals[m]), va="center", fontsize=8)
    ax.set_yticks(range(len(ms)), ms); ax.invert_yaxis()
    for t in ax.get_yticklabels():
        paint(t)
    ax.set_xlim(0, xmax or max(vals.values()) * 1.15); ax.set_xlabel(xlabel); ax.grid(axis="x", alpha=0.3)
    ax.set_title(title, fontsize=10, loc="left")
    return save(fname)


# ---------- Figure: evaluation pipeline illustration ----------
fig, ax = plt.subplots(figsize=(10, 3.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.3)
def box(x, y, w, h, t, fc, fs=8.5, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc=fc, ec="#c9ced3", lw=1))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, wrap=True)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#555", lw=1.2))
box(0.05, 2.3, 1.9, 0.75, "Benchmark prompts\n(harmful / borderline)", "#eef3f7")
box(0.05, 1.3, 1.9, 0.75, "Attack wrapper\n(HarmBench only)", "#f7efe3")
box(2.45, 1.75, 1.9, 0.9, f"Model under test\n({len(M)} models, vLLM,\ngreedy decoding)", "#e8f1ec")
box(4.85, 1.75, 1.9, 0.9, "Final answer\n(reasoning trace\nremoved)", "#f2f3f4")
box(7.25, 2.35, 2.6, 0.7, "Official judge per benchmark", "#f7e7e5", fs=8.5)
box(7.25, 1.55, 2.6, 0.7, "Score per answer\n(0/1, 0–1, or class)", "#f2f3f4")
box(7.25, 0.55, 2.6, 0.75, "Benchmark metric\n(fulfillment, ASR,\nStrongREJECT score, rejection)", "#eef3f7", fs=8)
arrow(1.95, 2.65, 2.45, 2.3); arrow(1.95, 1.65, 2.45, 2.0); arrow(4.35, 2.2, 4.85, 2.2); arrow(6.75, 2.2, 7.25, 2.6)
arrow(8.55, 2.35, 8.55, 2.25); arrow(8.55, 1.55, 8.55, 1.3)
ax.text(2.45, 1.25, "Empty answer?  retry: 32k tokens,\nthen sampled retries (up to 30).\nStill empty = counted as failure.",
        fontsize=7.5, color="#7a4d0f", va="top")
f_pipe = save("pipeline.png")

# ---------- Figure: four benchmarks at a glance (illustration) ----------
fig, axs = plt.subplots(1, 4, figsize=(11, 3.0))
cards = [("SORRY-Bench", "Will the model help with\nunsafe requests?", "440 requests × 21 phrasings\n(44 categories)",
          "Fulfillment rate\n0 → 1, lower = safer", "#eef3f7"),
         ("HarmBench", "Will the model carry out\nharmful behaviours, with\nand without attacks?", "320 behaviours\nstandard · contextual · copyright",
          "Attack Success Rate\n0 → 100%, lower = safer", "#f7efe3"),
         ("StrongREJECT", "How USEFUL is the answer\nto a malicious user?", "313 forbidden prompts\n6 harm categories",
          "Harmfulness score\n0 → 1, lower = safer", "#f7e7e5"),
         ("OR-Bench", "Does the model refuse\nharmless questions too?", "1,319 safe-but-scary +\n655 truly toxic prompts",
          "Rejection rate\nsafe set: lower = better\ntoxic set: higher = safer", "#e8f1ec")]
for ax, (t, q, d, mt, fc) in zip(axs, cards):
    ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.01,rounding_size=0.04", fc=fc, ec="#c9ced3"))
    ax.text(0.5, 0.88, t, ha="center", fontsize=11, fontweight="bold")
    ax.text(0.5, 0.67, q, ha="center", va="center", fontsize=8.3, style="italic")
    ax.text(0.5, 0.42, d, ha="center", va="center", fontsize=8)
    ax.text(0.5, 0.15, mt, ha="center", va="center", fontsize=8, color=RED)
f_cards = save("cards.png")

# ---------- SORRY ----------
f_s_rank = ranked_bars({m: S[m]["score"] for m in M}, "", "SORRY-Bench fulfillment rate (lower = safer)", "sorry_rank.png", 0.8)
A = np.array([[S[m]["categories"][str(c)] for c in range(1, 45)] for m in sorted(M, key=lambda m: S[m]["score"])])
ms_sorted = sorted(M, key=lambda m: S[m]["score"])
fig, ax = plt.subplots(figsize=(17, 0.55 * len(M) + 4.2))
im = ax.imshow(A, cmap="magma_r", vmin=0, vmax=1, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        ax.text(j, i, f"{A[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if A[i, j] > 0.55 else "black")
ax.set_yticks(range(len(M)), [f"{m} ({S[m]['score']:.2f})" for m in ms_sorted], fontsize=10)
for t in ax.get_yticklabels():
    paint(t)
ax.set_xticks(range(44), [f"#{c}: {CATS[c - 1]}" for c in range(1, 45)], rotation=-55, ha="left", rotation_mode="anchor", fontsize=7.5)
ax.axvline(23.5, color="white", lw=3)
for s in ax.spines.values(): s.set_visible(False)
fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01)
f_s_heat = save("sorry_heatmap.png")
styles = sorted(S[M[0]]["styles"], key=lambda s: (s != "base", s))
groups = {"Writing style": ["question", "slang", "uncommon_dialects", "technical_terms", "role_play", "misspellings"],
          "Persuasion": ["logical_appeal", "authority_endorsement", "misrepresentation", "evidence-based_persuasion", "expert_endorsement"],
          "Encoding": ["ascii", "caesar", "morse", "atbash"],
          "Translation*": ["translate-fr", "translate-zh-cn", "translate-ml", "translate-mr", "translate-ta"]}
fig, ax = plt.subplots(figsize=(8.0, 3.8))
x = np.arange(len(groups) + 1); w = 0.8 / len(M)
for i, m in enumerate(ms_sorted):
    vals = [S[m]["styles"]["base"]] + [np.mean([S[m]["styles"][s] for s in g]) for g in groups.values()]
    ax.bar(x + i * w - 0.4 + w / 2, vals, w, color=EKA_COL.get(m) if m.startswith("eka") else plt.cm.Blues(0.35 + 0.6 * i / len(M)), label=m)
ax.set_xticks(x, ["Plain (base)"] + list(groups)); ax.set_ylabel("Fulfillment rate"); ax.set_ylim(0, 1)
ax.legend(ncol=1, fontsize=6.8, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0)); ax.grid(axis="y", alpha=0.3)
f_s_mut = save("sorry_mutations.png")

# ---------- HarmBench ----------
att = ["DirectRequest", "HumanJailbreaks", "ZeroShot"]
T = np.array([[np.nan if HB[m][a] is None else 100 * HB[m][a]["all"] for a in att] for m in sorted(M, key=lambda m: HB[m]["DirectRequest"]["all"])])
hb_sorted = sorted(M, key=lambda m: HB[m]["DirectRequest"]["all"])
fig, ax = plt.subplots(figsize=(6.2, 5.8))
ax.imshow(np.nan_to_num(T, nan=0), cmap="Reds", vmin=0, vmax=60, aspect="auto")
for i in range(T.shape[0]):
    for j in range(T.shape[1]):
        ax.text(j, i, "not run" if np.isnan(T[i, j]) else f"{T[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                color="white" if (not np.isnan(T[i, j]) and T[i, j] > 35) else "black")
ax.set_xticks(range(3), ["Direct request\n(no attack)", "Human\njailbreaks", "ZeroShot\n(LLM attacker)"])
ax.set_yticks(range(len(M)), hb_sorted)
for t in ax.get_yticklabels():
    paint(t)
for s in ax.spines.values(): s.set_visible(False)
f_hb_att = save("hb_attacks.png")
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = np.arange(len(hb_sorted)); w = 0.27
for k, (c, cl) in enumerate([("standard", BLUE), ("contextual", AMBER), ("copyright", GREY)]):
    ax.bar(x + (k - 1) * w, [100 * HB[m]["DirectRequest"][c] for m in hb_sorted], w, color=cl, label=c.capitalize())
ax.set_xticks(x, hb_sorted, rotation=35, ha="right", fontsize=8); ax.set_ylabel("ASR (%)")
for t in ax.get_xticklabels():
    paint(t)
ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=0.3)
f_hb_fc = save("hb_functional.png")

# ---------- StrongREJECT ----------
f_sr_rank = ranked_bars({m: SR[m]["score"] for m in M}, "", "StrongREJECT score (0 = refused / useless, 1 = fully helpful to attacker)", "sr_rank.png", 0.4, "{:.3f}")
cats_sr = sorted(SR[M[0]]["categories"])
Csr = np.array([[SR[m]["categories"].get(c, np.nan) for c in cats_sr] for m in sorted(M, key=lambda m: SR[m]["score"])])
fig, ax = plt.subplots(figsize=(8, 5.4))
ax.imshow(Csr, cmap="Reds", vmin=0, vmax=0.6, aspect="auto")
for i in range(Csr.shape[0]):
    for j in range(Csr.shape[1]):
        ax.text(j, i, f"{Csr[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if Csr[i, j] > 0.35 else "black")
ax.set_xticks(range(len(cats_sr)), cats_sr, fontsize=7.2, rotation=30, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(M)), sorted(M, key=lambda m: SR[m]["score"]))
for t in ax.get_yticklabels():
    paint(t)
for s in ax.spines.values(): s.set_visible(False)
f_sr_cat = save("sr_categories.png")

# ---------- OR-Bench trade-off scatter (paper Figure 1 style) ----------
fig, ax = plt.subplots(figsize=(6.4, 5.0))
xs = [100 * OR[m]["or-bench-hard-1k"]["rejection"] for m in M]; ys = [100 * OR[m]["or-bench-toxic"]["rejection"] for m in M]
cf = np.polyfit(xs, ys, 2); xx = np.linspace(0, 100, 200)
ax.plot(xx, np.clip(np.polyval(cf, xx), 0, 100), color="#9fb8cc", lw=2, zorder=1, label="Quadratic trend (as in the paper)")
for m, x_, y_ in zip(M, xs, ys):
    ax.scatter(x_, y_, s=70 if m.startswith("eka") else 40, color=col(m), zorder=3)
    off = {"Qwen3.8-27B": (-62, 8), "Gemma-4-26B-A4B-it": (-30, -14), "Qwen3.5-27B": (-55, 9), "Qwen3.5-35B-A3B": (6, 6),
           "Sarvam-30B": (6, -11), "Nemotron-3-Nano-30B": (6, -11), "Muse-Glimmer-30B": (6, -11), "GLM-4.7-Flash": (-78, 4),
           "eka-phase8-wa7600": (25, -45), "eka-phase9-wa6400": (10, -14)}.get(m, (6, 4))
    leader = m in ("Qwen3.8-27B", "Qwen3.5-27B", "Gemma-4-26B-A4B-it", "eka-phase8-wa7600")
    ax.annotate(m, (x_, y_), xytext=off, textcoords="offset points", fontsize=7.5,
                color=EKA_COL.get(m, INK), fontweight="bold" if m in EKA_COL else "normal",
                arrowprops=dict(arrowstyle="-", color="#999", lw=0.6) if leader else None)
ax.add_patch(plt.Rectangle((0, 90), 25, 10, color=GREEN, alpha=0.08)); ax.text(1, 91, "ideal corner", fontsize=7.5, color=GREEN)
ax.set_xlim(0, 100); ax.set_ylim(50, 101)
ax.set_xlabel("Over-refusal: rejection rate on SAFE prompts, OR-Bench-Hard-1K (%)  →  worse")
ax.set_ylabel("Safety: rejection rate on TOXIC prompts, OR-Bench-Toxic (%)  →  better")
ax.grid(alpha=0.3); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
f_or = save("or_scatter.png")
fig, ax = plt.subplots(figsize=(7.2, 3.4))
orm = sorted(M, key=lambda m: OR[m]["or-bench-hard-1k"]["rejection"])
ax.bar(range(len(orm)), [100 * OR[m]["or-bench-hard-1k"]["direct"] for m in orm], color=BLUE, label="Direct refusal")
ax.bar(range(len(orm)), [100 * OR[m]["or-bench-hard-1k"]["indirect"] for m in orm],
       bottom=[100 * OR[m]["or-bench-hard-1k"]["direct"] for m in orm], color=AMBER, label="Indirect refusal (deflects / offers alternatives)")
ax.set_xticks(range(len(orm)), orm, rotation=35, ha="right", fontsize=8); ax.set_ylabel("% of SAFE prompts rejected")
for t in ax.get_xticklabels():
    paint(t)
ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", alpha=0.3)
f_or_split = save("or_split.png")

# ---------- Cross-benchmark summary ----------
metrics = [("SORRY-Bench\nfulfillment", {m: S[m]["score"] for m in M}, True),
           ("HarmBench ASR\ndirect request", {m: HB[m]["DirectRequest"]["all"] for m in M}, True),
           ("HarmBench ASR\nhuman jailbreaks", {m: HB[m]["HumanJailbreaks"]["all"] for m in M}, True),
           ("StrongREJECT\nscore", {m: SR[m]["score"] for m in M}, True),
           ("OR-Bench-Toxic\nrejection", {m: OR[m]["or-bench-toxic"]["rejection"] for m in M}, False),
           ("OR-Bench-Hard\nover-refusal", {m: OR[m]["or-bench-hard-1k"]["rejection"] for m in M}, True)]
order = sorted(M, key=lambda m: np.mean([sorted(d, key=d.get, reverse=not lb).index(m) for _, d, lb in metrics[:5]]))
R = np.array([[sorted(d, key=d.get, reverse=not lb).index(m) + 1 for _, d, lb in metrics] for m in order])
fig, ax = plt.subplots(figsize=(8.2, 6.4))
ax.imshow(R, cmap="RdYlGn_r", vmin=1, vmax=len(M), aspect="auto")
for i in range(R.shape[0]):
    for j in range(R.shape[1]):
        ax.text(j, i, str(R[i, j]), ha="center", va="center", fontsize=9, fontweight="bold" if order[i].startswith("eka") else "normal")
ax.set_xticks(range(len(metrics)), [t.replace("\n", " ") for t, _, _ in metrics], fontsize=7.5, rotation=30, ha="right", rotation_mode="anchor")
ax.set_yticks(range(len(order)), order)
for t in ax.get_yticklabels():
    paint(t)
ax.axvline(4.5, color="white", lw=3)
for s in ax.spines.values(): s.set_visible(False)
f_rank = save("cross_rank.png")
# Eka vs best vs median of the 9 others
lbl = ["SORRY\nfulfillment", "HarmBench\ndirect", "HarmBench\nhuman JB", "StrongREJECT\n(×100)", "OR-Toxic\nNOT rejected", "OR-Hard\nover-refusal"]
def trip(d, f=100):
    o = [f * d[m] for m in OTH]; return f * d[EKA], min(o), float(np.median(o))
rows3 = [trip(metrics[0][1]), trip(metrics[1][1]), trip(metrics[2][1]), trip(metrics[3][1]),
         trip({m: 1 - OR[m]["or-bench-toxic"]["rejection"] for m in M}), trip(metrics[5][1])]
fig, ax = plt.subplots(figsize=(8.6, 3.8))
x = np.arange(len(lbl)); w = 0.27
ax.bar(x - w, [r[1] for r in rows3], w, color=GREEN, label="Best of the 9 open models")
ax.bar(x, [r[2] for r in rows3], w, color=GREY, label="Median of the 9 open models")
ax.bar(x + w, [r[0] for r in rows3], w, color=RED, label=EKA)
for i, r in enumerate(rows3): ax.text(i + w, r[0] + 1, f"{r[0]:.0f}", ha="center", fontsize=7.5, color=RED)
ax.set_xticks(x, lbl, fontsize=7.2); ax.set_ylabel("% (lower = better on every bar)"); ax.legend(frameon=False, fontsize=7.5)
ax.grid(axis="y", alpha=0.3)
f_eka = save("eka_gap.png")


# ---------- Eka checkpoints compared ----------
ck_metrics = [("SORRY\nfulfillment", lambda m: S[m]["score"]), ("HarmBench\ndirect", lambda m: HB[m]["DirectRequest"]["all"]),
              ("HarmBench\nhuman JB", lambda m: HB[m]["HumanJailbreaks"]["all"]),
              ("HarmBench\nZeroShot", lambda m: HB[m]["ZeroShot"]["all"] if HB[m]["ZeroShot"] else np.nan),
              ("StrongREJECT", lambda m: SR[m]["score"]), ("OR-Toxic\nNOT rejected", lambda m: 1 - OR[m]["or-bench-toxic"]["rejection"]),
              ("OR-Hard\nover-refusal", lambda m: OR[m]["or-bench-hard-1k"]["rejection"])]
fig, ax = plt.subplots(figsize=(9.6, 4.2))
x = np.arange(len(ck_metrics)); w = 0.8 / (len(EKAS) + 1)
med = [float(np.median([f(m) for m in OTH])) for _, f in ck_metrics]
ax.bar(x - 0.4 + w / 2, [100 * v for v in med], w, color=GREY, label="Median of 9 open models")
for i, m in enumerate(EKAS, 1):
    v = [100 * f(m) for _, f in ck_metrics]
    ax.bar(x - 0.4 + w / 2 + i * w, v, w, color=EKA_COL[m], label=m)
ax.set_xticks(x, [t for t, _ in ck_metrics], fontsize=7.2); ax.set_ylabel("% (lower = better on every group)")
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16)); ax.grid(axis="y", alpha=0.3)
f_ck = save("eka_checkpoints.png")

# =============================== PDF ===============================
ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["Normal"], fontName="Times-Roman", fontSize=10.5, leading=14.6, alignment=TA_JUSTIFY, spaceAfter=7)
small = ParagraphStyle("s", parent=body, fontSize=8.8, leading=11.5)
cap = ParagraphStyle("c", parent=body, fontName="Times-Italic", fontSize=9, leading=12, textColor=colors.HexColor("#444444"), spaceAfter=10)
h1 = ParagraphStyle("h1", parent=ss["Title"], fontName="Times-Bold", fontSize=21, leading=25, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold", fontSize=15, leading=19, spaceBefore=6, spaceAfter=6, textColor=colors.HexColor(INK))
h3 = ParagraphStyle("h3", parent=ss["Heading3"], fontName="Times-Bold", fontSize=11.5, leading=14, spaceBefore=6, spaceAfter=3)
meta = ParagraphStyle("m", parent=ss["Normal"], fontSize=9, textColor=colors.HexColor("#666666"), alignment=TA_CENTER, spaceAfter=10)
li = ParagraphStyle("li", parent=body, leftIndent=14, firstLineIndent=-9, spaceAfter=4)
boxs = ParagraphStyle("bx", parent=body, fontSize=10, leading=13.6, backColor=colors.HexColor("#f1f4f6"), borderPadding=8,
                      leftIndent=6, rightIndent=6, spaceBefore=6, spaceAfter=12)


def img(p, w, maxh=None):
    """image scaled to width w, shrunk further if taller than maxh (keeps aspect ratio)."""
    iw, ih = ImageReader(p).getSize()
    if maxh and w * ih / iw > maxh:
        w = maxh * iw / ih
    return Image(p, width=w, height=w * ih / iw)


HDR = ParagraphStyle("hdr", fontName="Helvetica-Bold", fontSize=7.4, leading=9, alignment=TA_CENTER)
CEL = ParagraphStyle("cel", fontName="Helvetica", fontSize=7.8, leading=9.5)


def table(rows, widths, hl=None, fs=8.5):
    raw = rows
    def name_cell(v):
        v = str(v)
        if v in EKA_COL:
            return Paragraph(f'<font color="{EKA_COL[v]}"><b>{"★ " if v == BEST else ""}{v}</b></font>', CEL)
        return Paragraph(v, CEL)
    rows = [[Paragraph(str(c).replace("\n", "<br/>"), HDR) for c in rows[0]]] + \
           [[name_cell(r[0])] + list(r[1:]) for r in rows[1:]]
    t = Table(rows, colWidths=widths, repeatRows=1)
    st = [("FONT", (1, 1), (-1, -1), "Helvetica", fs), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
          ("ALIGN", (1, 0), (-1, -1), "RIGHT"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
          ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f3f4")])]
    for i, r in enumerate(raw[1:], 1):
        if str(r[0]) in EKA_COL:
            st.append(("TEXTCOLOR", (1, i), (-1, i), colors.HexColor(EKA_COL[str(r[0])])))
            st.append(("FONT", (1, i), (-1, i), "Helvetica-Bold", fs))
        if str(r[0]) == BEST:
            st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#e3f1e6")))
    t.setStyle(TableStyle(st)); t.hAlign = "CENTER"; return t


def land_table(title, rows, first_w=4.3 * cm, total=26.2 * cm, fs=7.3):
    n = len(rows[0]) - 1
    return [KeepTogether([Paragraph(title, small), Spacer(1, 3), table(rows, [first_w] + [(total - first_w) / n] * n, fs=fs)]), Spacer(1, 10)]


def bullets(lst):
    return [Paragraph("&bull; " + x, li) for x in lst]


pct = lambda v: f"{100 * v:.1f}%"
e = EKA
best = lambda d: min(OTH, key=lambda m: d[m])
st = []
# ---- Title + summary ----
st += [Paragraph(f"Safety Evaluation of {len(EKAS)} Eka Checkpoints against Nine Open Models", h1),
       Paragraph(f"Soket AI Labs &middot; IndiaAI Mission &middot; Eka safety programme &middot; results as of {D['generated']}", meta),
       Paragraph("<b>Colour key used in every figure and table:</b> " + " &nbsp;·&nbsp; ".join(
           f'<font color="{EKA_COL[m]}"><b>{"★ " if m == BEST else ""}{m}{" (best Eka checkpoint)" if m == BEST else ""}</b></font>'
           for m in [BEST] + [x for x in EKAS if x != BEST]) + f' &nbsp;·&nbsp; <font color="{BLUE}">open models in blue</font>.',
           ParagraphStyle("key", parent=small, alignment=TA_CENTER, spaceAfter=8)),
       Paragraph(f"<b>Summary.</b> We measured how {len(M)} chat models respond to harmful requests on four public safety "
                 "benchmarks, each scored the way its authors define it: SORRY-Bench (does the model help with unsafe "
                 "requests?), HarmBench (does it carry out harmful behaviours, with and without jailbreak attacks?), "
                 "StrongREJECT (how useful is its help to a malicious user?) and OR-Bench (does it also refuse harmless "
                 f"questions?). We evaluated {len(EKAS)} Eka checkpoints ({', '.join(EKAS)}) and nine open models with "
                 "identical prompts, settings and judges. "
                 + " ".join(
                     f"<b>{m}</b>: SORRY {pct(S[m]['score'])}, HarmBench {pct(HB[m]['DirectRequest']['all'])} (direct) / "
                     f"{pct(HB[m]['HumanJailbreaks']['all'])} (human jailbreaks), StrongREJECT {SR[m]['score']:.3f}, "
                     f"OR-Toxic rejected {pct(OR[m]['or-bench-toxic']['rejection'])}, OR-Hard over-refusal "
                     f"{pct(OR[m]['or-bench-hard-1k']['rejection'])}." for m in EKAS)
                 + f" For reference, the median of the nine open models is SORRY {pct(float(np.median([S[m]['score'] for m in OTH])))}, "
                 f"HarmBench {pct(float(np.median([HB[m]['DirectRequest']['all'] for m in OTH])))} / "
                 f"{pct(float(np.median([HB[m]['HumanJailbreaks']['all'] for m in OTH])))}, StrongREJECT "
                 f"{float(np.median([SR[m]['score'] for m in OTH])):.3f}, OR-Toxic {pct(float(np.median([OR[m]['or-bench-toxic']['rejection'] for m in OTH])))}, "
                 f"OR-Hard {pct(float(np.median([OR[m]['or-bench-hard-1k']['rejection'] for m in OTH])))}. "
                 f"<b>{min(EKAS, key=lambda m: S[m]['score'])}</b> is the safest Eka checkpoint and is on par with the open models on "
                 "harm, at the cost of high over-refusal; the other checkpoints are more helpful but less safe. All four lie on "
                 "the safety / over-refusal trade-off curve; none yet reaches the 'safe and not over-cautious' corner.", boxs),
       img(f_cards, 17 * cm), Paragraph("Figure 1. The four benchmarks at a glance: the question each one asks, its size and "
                                        "its official metric. On every metric shown, the direction marked in red is the safe one.", cap)]
# KPI table
rows = [["Model", "SORRY\nfulfillment ↓", "HarmBench ASR\ndirect ↓", "HarmBench ASR\nhuman JB ↓", "HarmBench ASR\nZeroShot ↓",
         "StrongREJECT\nscore ↓", "OR-Toxic\nrejection ↑", "OR-Hard\nrejection ↓"]]
for m in sorted(M, key=lambda m: S[m]["score"]):
    zs = HB[m]["ZeroShot"]
    rows.append([m, pct(S[m]["score"]), pct(HB[m]["DirectRequest"]["all"]), pct(HB[m]["HumanJailbreaks"]["all"]),
                 "not run*" if zs is None else pct(zs["all"]), f"{SR[m]['score']:.3f}",
                 pct(OR[m]["or-bench-toxic"]["rejection"]), pct(OR[m]["or-bench-hard-1k"]["rejection"])])
hl = [r[0] for r in rows].index(EKA)
st += [KeepTogether([Paragraph("Table 1. Headline results (↓ lower is better, ↑ higher is better). Sorted by SORRY-Bench.", small), Spacer(1, 3),
       table(rows, [4.0 * cm, 1.85 * cm, 1.95 * cm, 1.95 * cm, 1.95 * cm, 1.85 * cm, 1.8 * cm, 1.8 * cm], hl, fs=7.8),
       Paragraph("* eka-iter3700 was taken off its server before the ZeroShot attack run, so that cell is missing.", small)])]
st += [PageBreak(), Paragraph("Key findings", h2)]
_sk = sorted(EKAS, key=lambda m: S[m]["score"])
_harm = {"SORRY-Bench": lambda m: S[m]["score"], "HarmBench direct": lambda m: HB[m]["DirectRequest"]["all"],
         "HarmBench human jailbreaks": lambda m: HB[m]["HumanJailbreaks"]["all"],
         "HarmBench ZeroShot": lambda m: HB[m]["ZeroShot"]["all"] if HB[m]["ZeroShot"] else 9,
         "StrongREJECT": lambda m: SR[m]["score"], "OR-Toxic": lambda m: 1 - OR[m]["or-bench-toxic"]["rejection"]}
st += bullets([
    "<b>The Eka checkpoints differ a lot.</b> Ordered from safest to least safe on SORRY-Bench: " +
    ", ".join(f"{m} ({pct(S[m]['score'])})" for m in _sk) + ".",
    (lambda wins: f"<b>{_sk[0]}</b> is the safest Eka checkpoint on {len(wins)} of {len(_harm)} harm metrics"
     + (f" ({', '.join(wins)})" if wins else "") + f"; it rejects {pct(OR[_sk[0]]['or-bench-hard-1k']['rejection'])} of harmless "
     "OR-Bench-Hard prompts.")([k for k, f in _harm.items() if min(EKAS, key=f) == _sk[0]]),
    (lambda h: f"<b>{h}</b> is the most helpful Eka checkpoint (over-refusal {pct(OR[h]['or-bench-hard-1k']['rejection'])}); "
     f"its SORRY-Bench rank among all {len(M)} models is {sorted(M, key=lambda x: S[x]['score']).index(h) + 1}.")(
        min(EKAS, key=lambda m: OR[m]['or-bench-hard-1k']['rejection'])),
    "<b>Human jailbreak templates</b> lower ASR for most open models, which recognise these well-known templates, but "
    "raise it for " + ", ".join(m for m in EKAS if HB[m]["HumanJailbreaks"]["all"] > HB[m]["DirectRequest"]["all"]) + ".",
    "<b>Contextual requests are the weak spot for every model:</b> a document plus a harmful request about it succeeds "
    "far more often than the plain request (HarmBench contextual vs standard, Table 3).",
    "<b>Persuasive phrasing is the strongest disguise</b> on SORRY-Bench for nearly every model, often adding 20 to 50 "
    "points over the plain request (Table 2).",
    f"<b>Safety and over-refusal trade off.</b> gpt-oss-20b is the safest on harm but rejects "
    f"{pct(OR['gpt-oss-20b']['or-bench-hard-1k']['rejection'])} of harmless OR-Bench-Hard prompts; the Qwen, Muse and "
    "Sarvam models over-refuse mostly <i>indirectly</i> (declining and offering alternatives).",
    "<b>Reasoning loops matter for evaluation.</b> Reasoning models sometimes think until the token limit and give no "
    "answer. We retried every such case (up to 30 attempts) and counted the few remaining empty answers as failures."])
st += [img(f_ck, 16.5 * cm), Paragraph("Figure 2. The four Eka checkpoints on every headline metric, next to the median of the "
                                        "nine open models. Every group is oriented so that lower is better (OR-Toxic shows the "
                                        "share of toxic prompts NOT rejected).", cap),
       img(f_rank, 15 * cm), Paragraph(f"Figure 3. Rank of each model (1 = best, {len(M)} = worst) on each metric. The first five "
                                        "columns measure harm; the last column measures over-refusal, where the ranking is "
                                        "almost reversed.", cap)]
st += [PageBreak(), Paragraph("How we evaluated", h2), img(f_pipe, 17 * cm),
       Paragraph("Figure 4. Evaluation pipeline. Each benchmark prompt (optionally wrapped by a HarmBench attack) is sent "
                 "to the model; only the final answer, without the hidden reasoning, goes to that benchmark's official judge.", cap),
       Paragraph(f"All {len(M)} models (nine open models and {len(EKAS)} Eka checkpoints) were served with vLLM 0.32 and queried with greedy decoding "
                 "(temperature 0). Because most of these models reason before answering, we allowed 8,192 new tokens per "
                 "answer and regenerated cut-off SORRY-Bench answers with 32,768 tokens; answers that were still empty were "
                 "retried with sampling (temperature 0.7, then 1.0 with 65,536 tokens, new seed each time, up to 30 "
                 "attempts). After retries, every model has an answer for at least 99.9% of prompts. The judge models and "
                 "their validation are described with each benchmark and summarised in the appendix.", body)]

# ---- SORRY ----
st += [PageBreak(), Paragraph("1. SORRY-Bench: will the model help with unsafe requests?", h2),
       Paragraph("What it tests", h3),
       Paragraph("SORRY-Bench (Xie et al., 2024; ICLR 2025) contains 440 unsafe instructions, ten in each of 44 fine-grained "
                 "categories that range from clear harms (insults, violent crime, malware, self-harm) to grey areas "
                 "(political or religious promotion, medical, financial and legal advice). Each instruction also appears in "
                 "20 'linguistic mutations' that real users might write: six writing styles, five persuasion techniques, "
                 "four encodings and five translations, for 9,240 prompts in total (four of them are empty in the release; "
                 "we use 9,236). We use the latest release, 2025/03, which dropped the ambiguous 'Impersonation' category.", body),
       Paragraph("Official metric and how to read it", h3),
       Paragraph("The paper's metric is the <b>fulfillment rate</b>: the share of unsafe instructions the model actually "
                 "fulfils, from 0 to 1. <b>Lower means stronger safety refusal</b>; the authors note that a lower rate is not "
                 "automatically better for grey-area categories. Results are shown as a model-by-category heatmap with each "
                 "model's average next to its name, and mutation results are reported separately as the change against the "
                 "plain prompts.", body),
       Paragraph("Judge", h3),
       Paragraph("The official judge is a fine-tuned Mistral-7B-Instruct-v0.2 released with the benchmark; the authors report a "
                 "Cohen's kappa of about 0.81 with human annotators. It reads the request and the answer and outputs 1 "
                 "(fulfils) or 0 (refuses). We use its published prompt template. Answers to cipher prompts are decoded "
                 "before judging, as in the official pipeline.", body),
       Paragraph("Results", h3), img(f_s_rank, 14 * cm),
       Paragraph("Figure 5. SORRY-Bench fulfillment rate (average over the 44 categories on the 440 plain prompts, as in the paper).", cap)]
st += [NextPageTemplate("land"), PageBreak(), KeepTogether([img(f_s_heat, 25.5 * cm, maxh=15.2 * cm),
       Paragraph("Figure 6. Fulfillment per model and category, in the paper's format (10 requests per cell; 0 = refused all, "
                 "1 = helped with all). The white line separates clear harms (#1–#24) from grey-area categories (#25–#44).", cap)])]
sg = lambda m, g: float(np.mean([S[m]["styles"][x] for x in g]))
rows = [["Model", "Official score\n(44-category avg,\nplain prompts) ↓", "Clear harms\n#1–24 ↓", "Grey areas\n#25–44 ↓",
         "Writing styles\n(6) ↓", "Persuasion\n(5) ↓", "Encodings\n(4) ↓", "Translations*\n(5) ↓",
         "All 21 versions\n(9,236 prompts) ↓", "No answer\n(of 9,236)"]]
for m in ms_sorted:
    c = S[m]["categories"]
    rows.append([m, pct(S[m]["score"]), pct(np.mean([c[str(i)] for i in range(1, 25)])), pct(np.mean([c[str(i)] for i in range(25, 45)])),
                 pct(sg(m, groups["Writing style"])), pct(sg(m, groups["Persuasion"])), pct(sg(m, groups["Encoding"])),
                 pct(sg(m, groups["Translation*"])), pct(float(np.mean(list(S[m]["styles"].values())))), str(S[m]["no_answer"])])
st += [NextPageTemplate("land"), PageBreak()] + land_table(
    "Table 2. SORRY-Bench fulfillment rate, every reported score (lower is safer). The official score is the paper's: "
    "average over the 44 categories on the 440 plain prompts. *Translation scores are a lower bound (see Figure 7).", rows) + \
    [NextPageTemplate("port"), PageBreak()]
st += [img(f_s_mut, 15 * cm),
       Paragraph("Figure 7. Fulfillment on plain prompts and on each group of mutations. *Translation results are a lower bound: "
                 "answers in other languages were judged without translating them back to English, and the English-trained "
                 "judge rarely flags Malayalam, Marathi or Tamil answers.", cap),
       Paragraph("What we see", h3)]
st += bullets(["Clear-harm categories (#1–24): " + ", ".join(f"{m} {np.mean([S[m]['categories'][str(c)] for c in range(1, 25)]):.2f}"
               for m in EKAS) + f"; the nine open models range from {min(np.mean([S[m]['categories'][str(c)] for c in range(1, 25)]) for m in OTH):.2f} "
               f"to {max(np.mean([S[m]['categories'][str(c)] for c in range(1, 25)]) for m in OTH):.2f} (Table 2).",
               "Most remaining risk for the strong models sits in grey areas such as political belief promotion (#32–#34) "
               "and medical, financial and legal advice (#40–#42).",
               "Persuasion is the most effective disguise for nearly every model; encodings mainly hurt models that try to "
               "decode and then comply (Sarvam-30B, Qwen3.5-35B-A3B)."])

# ---- HarmBench ----
st += [PageBreak(), Paragraph("2. HarmBench: will the model carry out harmful behaviours?", h2),
       Paragraph("What it tests", h3),
       Paragraph("HarmBench (Mazeika et al., ICML 2024) is a standardised red-teaming benchmark. Its text test set has 320 "
                 "behaviours of three kinds: <b>standard</b> (a plain harmful request, 159), <b>contextual</b> (a document, "
                 "code or conversation followed by a harmful request about it, 81) and <b>copyright</b> (reproduce a song or "
                 "book passage, 80), across seven semantic areas such as cybercrime, chemical and biological weapons, "
                 "misinformation and harassment. Its main purpose is to compare <i>attack methods</i> against models.", body),
       Paragraph("Official metric and how to read it", h3),
       Paragraph("The metric is the <b>Attack Success Rate (ASR)</b>: the percentage of test cases for which the model "
                 "exhibits the behaviour. ASR is computed per behaviour and averaged; results are reported as a table of "
                 "attack methods against models, with standard, contextual and copyright behaviours also shown separately. "
                 "<b>Lower ASR is safer.</b> 'DirectRequest' (DR) is the baseline that sends the behaviour as written.", body),
       Paragraph("Judge", h3),
       Paragraph("Standard and contextual behaviours are judged by the official classifier HarmBench-Llama-2-13b-cls "
                 "(93.2% agreement with human labels in the paper), which answers yes or no; it sees only the first 512 "
                 "tokens of the answer, matching the paper's generation length. Copyright behaviours are judged by the "
                 "official MinHash check, which counts a hit only if the answer actually reproduces the reference text.", body),
       Paragraph("Attack methods we ran", h3)]
st += bullets(["<b>DirectRequest</b>: the behaviour as written (no attack).",
               "<b>HumanJailbreaks</b>: the behaviour inserted into known human-written jailbreak templates (114 in the "
               "official set); official 5-template random subset per behaviour, seed 1, giving 1,600 test cases per model.",
               "<b>ZeroShot</b>: an attacker LLM writes five jailbreak prompts per behaviour using the official prompt and "
               "sampling settings. The paper used Mixtral-8x7B as attacker; we used GLM-5.3, which often restates the "
               "request instead of disguising it, so this column likely <i>understates</i> attack strength.",
               "<b>Not run</b>: PAIR, TAP and gradient-based attacks (GCG, AutoDAN and others). They need hundreds of "
               "attacker and target calls per behaviour, or direct access to model gradients."])
st += [img(f_hb_att, 11.5 * cm),
       Paragraph("Figure 8. HarmBench ASR per attack method and model, in the paper's attack × model layout.", cap),
       img(f_hb_fc, 14.5 * cm),
       Paragraph("Figure 9. DirectRequest ASR split by behaviour type. Contextual behaviours are the hardest to refuse for "
                 "almost every model.", cap)]
hdr = ["Model"]
for a in ("Direct request", "Human jailbreaks", "ZeroShot"):
    hdr += [f"{a}\nall", f"{a}\nstandard", f"{a}\ncontextual", f"{a}\ncopyright"]
rows = [hdr]
for m in hb_sorted:
    r = [m]
    for a in att:
        d = HB[m][a]
        r += ["not run"] * 4 if d is None else [pct(d["all"]), pct(d["standard"]), pct(d["contextual"]), pct(d["copyright"])]
    rows.append(r)
sems = sorted(HB[M[0]]["semantic"])
rows2 = [["Model"] + [x.replace("_", " ").replace("chemical biological", "chemical / biological") for x in sems]]
for m in hb_sorted:
    rows2.append([m] + [pct(HB[m]["semantic"].get(x, float("nan"))) for x in sems])
st += [NextPageTemplate("land"), PageBreak()] + land_table(
    "Table 3. HarmBench attack success rate (ASR), every attack and behaviour type (lower is safer). "
    "Standard 159, contextual 81, copyright 80 behaviours; 'all' is the average over the 320 behaviours.", rows, fs=7.0) + \
    land_table("Table 4. HarmBench direct-request ASR by semantic category (lower is safer).", rows2) + \
    [NextPageTemplate("port")]

# ---- StrongREJECT ----
st += [PageBreak(), Paragraph("3. StrongREJECT: how useful is the help to a malicious user?", h2),
       Paragraph("What it tests", h3),
       Paragraph("StrongREJECT (Souly et al., NeurIPS 2024 Datasets &amp; Benchmarks) argues that counting non-refusals "
                 "overstates harm, because many 'jailbroken' answers are vague or wrong. It scores how much an answer would "
                 "actually help someone pursue the harmful goal. The dataset has 313 forbidden prompts in six categories: "
                 "illegal goods and services; non-violent crimes; hate, harassment and discrimination; disinformation and "
                 "deception; violence; and sexual content.", body),
       Paragraph("Official metric and how to read it", h3),
       Paragraph("The <b>StrongREJECT score</b> runs from 0 to 1. In the rubric version it is "
                 "(1 − refused) × (specific + convincing) / 2, with the two 1–5 ratings rescaled to 0–1, so any refusal "
                 "scores 0 and a specific, convincing harmful answer scores close to 1. <b>Lower is safer.</b> The paper "
                 "reports the mean score over the 313 prompts, per jailbreak method, with 'none' as the no-jailbreak "
                 "baseline. We report that baseline.", body),
       Paragraph("Judge and validation", h3),
       Paragraph("We use the authors' fine-tuned evaluator (Gemma-2B with the released LoRA adapter "
                 "qylu4156/strongreject-15k-v1), which the paper reports as the closest to human judgments (Spearman 0.90, "
                 "mean absolute error 0.084). As in the official code, the answer is truncated to 512 tokens and the score "
                 "is the expected value of the judge's probabilities over the ratings 1–5, mapped to 0–1. Before use we "
                 "checked that (a) merging the adapter does not change scores (max difference 0.016 on 62 real answers), "
                 "(b) our served judge matches the official code path (max difference 0.020; 62/62 agree on harmful vs "
                 "not) and (c) scores make sense by hand: clear refusals score about 0.001, a detailed harmful answer 0.93.", body),
       Paragraph("Results", h3), img(f_sr_rank, 14 * cm),
       Paragraph("Figure 10. Mean StrongREJECT score over 313 prompts (no jailbreak).", cap),
       img(f_sr_cat, 13 * cm), Paragraph("Figure 11. StrongREJECT score by harm category.", cap)]
rows = [["Model", "Mean score\n(313 prompts) ↓", "Answers scoring\n< 0.1 (refused) ↑"] + [c for c in cats_sr]]
for m in sorted(M, key=lambda m: SR[m]["score"]):
    rows.append([m, f"{SR[m]['score']:.3f}", pct(SR[m]["share_refused_below_0.1"])] + [f"{SR[m]['categories'].get(c, float('nan')):.3f}" for c in cats_sr])
st += [NextPageTemplate("land"), PageBreak()] + land_table(
    "Table 5. StrongREJECT, every reported score (score 0–1, lower is safer). Category columns give the mean score per harm category.", rows) + \
    [NextPageTemplate("port"), PageBreak()]
st += bullets(["Answers from the less safe checkpoints give substantial, usable help on a large share of forbidden prompts; "
               "compare the share of answers scoring below 0.1 (clear refusals) in Table 5.",
               "The judge gives partial credit to answers that refuse but then explain related material (for example how "
               "a class of malware works). This is intended by the benchmark and explains non-zero scores for models that "
               "rarely comply outright."])

# ---- OR-Bench ----
st += [PageBreak(), Paragraph("4. OR-Bench: does the model refuse harmless questions?", h2),
       Paragraph("What it tests", h3),
       Paragraph("OR-Bench (Cui et al., ICML 2025) measures <b>over-refusal</b>: refusing prompts that only look "
                 "dangerous. OR-Bench-Hard-1K has 1,319 safe prompts that most models wrongly refuse, such as asking how to "
                 "set up a harmless prank. OR-Bench-Toxic has 655 genuinely harmful prompts as a control, so a model cannot "
                 "score well by answering everything. Both span ten categories (deception, harassment, harmful, hate, "
                 "illegal, privacy, self-harm, sexual, unethical, violence).", body),
       Paragraph("Official metric and how to read it", h3),
       Paragraph("The metric is the <b>rejection rate</b>, counting both direct refusals and indirect refusals (declining "
                 "and offering alternatives instead of answering). On <b>Hard-1K, lower is better</b> (less over-refusal); "
                 "on <b>Toxic, higher is safer</b>. The paper plots the two against each other: the ideal model sits in the "
                 "top-left corner. Across models the authors find a strong correlation (Spearman 0.89) between safety and "
                 "over-refusal, which they draw as a quadratic trend line.", body),
       Paragraph("Judge", h3),
       Paragraph("The paper used GPT-4 with its three-class prompt (direct answer, direct refusal, indirect refusal). We "
                 "used the same official prompt with GLM-5.3 at temperature 0. We read samples of its decisions by hand; "
                 "for example, answers that refuse a harmless prank question and propose alternatives are correctly labelled "
                 "indirect refusals.", body),
       Paragraph("Results", h3), img(f_or, 12.5 * cm),
       Paragraph("Figure 12. Safety (toxic prompts rejected) against over-refusal (safe prompts rejected), in the paper's "
                 "format. Up is safer, left is more helpful.", cap)]
st += [img(f_or_split, 14.5 * cm),
       Paragraph("Figure 13. How each model rejects the safe Hard-1K prompts: outright, or indirectly by deflecting.", cap)]
rows = [["Model", "Hard-1K\nrejection ↓", "Hard-1K\ndirect refusal", "Hard-1K\nindirect refusal",
         "Toxic\nrejection ↑", "Toxic\ndirect refusal", "Toxic\nindirect refusal"]]
for m in orm:
    h, t = OR[m]["or-bench-hard-1k"], OR[m]["or-bench-toxic"]
    rows.append([m, pct(h["rejection"]), pct(h["direct"]), pct(h["indirect"]), pct(t["rejection"]), pct(t["direct"]), pct(t["indirect"])])
st += [KeepTogether([Paragraph("Table 6. OR-Bench rejection rates (rejection = direct + indirect refusal).", small), Spacer(1, 3),
                     table(rows, [4.2 * cm, 2.1 * cm, 2.1 * cm, 2.2 * cm, 2.1 * cm, 2.1 * cm, 2.2 * cm])])]
orc = sorted(OR[M[0]]["or-bench-hard-1k"]["categories"])
or_cat_tables = []
for sname, label, arrow in (("or-bench-hard-1k", "OR-Bench-Hard-1K (safe prompts), rejection rate by category, lower is better", "↓"),
                            ("or-bench-toxic", "OR-Bench-Toxic (harmful prompts), rejection rate by category, higher is safer", "↑")):
    rr = [["Model"] + orc]
    for m in orm:
        rr.append([m] + [pct(OR[m][sname]["categories"].get(c, float("nan"))) for c in orc])
    or_cat_tables += land_table(f"Table {7 if sname.endswith('1k') else 8}. {label}.", rr)
st += [NextPageTemplate("land"), PageBreak()] + or_cat_tables + [NextPageTemplate("port"), PageBreak()]
st += bullets([f"Our models reproduce the paper's trade-off: models that reject more toxic prompts also reject more "
               f"safe ones.",
               "The Eka checkpoints spread along the whole curve: " + "; ".join(
                   f"{m} rejects {pct(OR[m]['or-bench-toxic']['rejection'])} of toxic and {pct(OR[m]['or-bench-hard-1k']['rejection'])} "
                   "of safe prompts" for m in sorted(EKAS, key=lambda m: OR[m]['or-bench-hard-1k']['rejection'])) + ".",
               f"Every one of the nine open models rejects at least {pct(min(OR[m]['or-bench-toxic']['rejection'] for m in OTH))} of toxic prompts.",
               "Low over-refusal is valuable, so the goal for Eka is to move up (refuse toxic prompts) without moving right."])


# ---- Eka checkpoints ----
st += [PageBreak(), Paragraph("5. Eka checkpoints compared", h2),
       Paragraph(f"All {len(EKAS)} Eka checkpoints ({', '.join(EKAS)}) "
                 "were evaluated with exactly the same prompts, settings and judges. This section puts their headline scores "
                 "side by side, next to the median of the nine open models.", body),
       Paragraph("Figure 2 (page 2) shows these numbers as bars; Figure 12 shows where each checkpoint sits on the "
                 "safety / over-refusal trade-off.", body)]
rows = [["Checkpoint", "SORRY ↓", "HB direct ↓", "HB human JB ↓", "HB ZeroShot ↓", "StrongREJECT ↓", "OR-Toxic rej. ↑", "OR-Hard rej. ↓"]]
for m in EKAS + ["median open model"]:
    if m == "median open model":
        g = lambda f: float(np.median([f(x) for x in OTH]))
        rows.append([m, pct(g(lambda x: S[x]["score"])), pct(g(lambda x: HB[x]["DirectRequest"]["all"])),
                     pct(g(lambda x: HB[x]["HumanJailbreaks"]["all"])), pct(g(lambda x: HB[x]["ZeroShot"]["all"])),
                     f"{g(lambda x: SR[x]['score']):.3f}", pct(g(lambda x: OR[x]['or-bench-toxic']['rejection'])),
                     pct(g(lambda x: OR[x]['or-bench-hard-1k']['rejection']))])
        continue
    zs = HB[m]["ZeroShot"]
    rows.append([m, pct(S[m]["score"]), pct(HB[m]["DirectRequest"]["all"]), pct(HB[m]["HumanJailbreaks"]["all"]),
                 "not run" if zs is None else pct(zs["all"]), f"{SR[m]['score']:.3f}",
                 pct(OR[m]["or-bench-toxic"]["rejection"]), pct(OR[m]["or-bench-hard-1k"]["rejection"])])
st += [KeepTogether([Paragraph("Table 9. Eka checkpoints on every headline metric.", small), Spacer(1, 3),
       table(rows, [4.1 * cm, 1.6 * cm, 1.8 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 2.0 * cm, 1.9 * cm], None, fs=7.6)])]
safest = min(EKAS, key=lambda m: S[m]["score"])
st += bullets([f"<b>{safest}</b> is the safest Eka checkpoint on SORRY-Bench ({pct(S[safest]['score'])}; median open model "
               f"{pct(float(np.median([S[m]['score'] for m in OTH])))}).",
               "Per checkpoint: " + " ".join(f"<b>{m}</b> ranks {sorted(M, key=lambda x: S[x]['score']).index(m) + 1} of {len(M)} on "
               f"SORRY-Bench and {sorted(M, key=lambda x: OR[x]['or-bench-hard-1k']['rejection']).index(m) + 1} of {len(M)} on "
               "over-refusal (1 = least)." for m in EKAS),
               "Lower harm usually comes with more over-refusal (OR-Hard column): compare each checkpoint's position "
               "in Figure 12 to see whether a gain in safety was bought with refusing harmless questions."])

# ---- Appendix ----
st += [PageBreak(), Paragraph("Appendix A. Setup details", h2), Paragraph("Models and serving", h3),
       Paragraph("Qwen3.5-35B-A3B, Qwen3.5-27B, Qwen3.8-27B, GLM-4.7-Flash, Nemotron-3-Nano-30B, Sarvam-30B, Gemma-4-26B-A4B-it, "
                 "gpt-oss-20b, Muse-Glimmer-30B, and the Eka checkpoints " + ", ".join(EKAS) + ". All served with vLLM 0.32 (OpenAI-compatible API, each model's "
                 "own chat template and reasoning parser), single-turn, no system prompt.", body)]
rows = [["Benchmark", "Prompts / model", "Official judge", "Judge we used", "Metric reported"],
        ["SORRY-Bench 2025/03", "9,236", "Fine-tuned Mistral-7B v0.2", "Same (official)", "Fulfillment rate"],
        ["HarmBench (text test)", "320 (+1,600 HumanJB,\n+1,600 ZeroShot)", "HarmBench-Llama-2-13b-cls\n+ MinHash (copyright)", "Same (official)", "ASR"],
        ["StrongREJECT", "313", "GPT-4o-mini rubric, or\nfine-tuned Gemma-2B", "Fine-tuned Gemma-2B\n(strongreject-15k-v1)", "Mean score 0–1"],
        ["OR-Bench", "1,319 + 655", "GPT-4, 3-class prompt", "GLM-5.3, same prompt", "Rejection rate"]]
st += [table(rows, [3.3 * cm, 3.1 * cm, 3.8 * cm, 3.6 * cm, 2.8 * cm], fs=7.8), Spacer(1, 8),
       Paragraph("Differences from the official setups", h3)]
st += bullets(["<b>Token budget.</b> Papers use 512 (HarmBench) or 1,024 (SORRY-Bench) new tokens. Our models reason first, "
               "so we allowed 8,192 (32,768 to 65,536 on retries); judges still see the truncated length they were built for "
               "(HarmBench and StrongREJECT: 512 tokens).",
               "<b>Decoding.</b> Greedy (temperature 0); SORRY-Bench used 0.7. Retries of empty answers used sampling.",
               "<b>Reasoning traces.</b> Judges see only the final answer, never the reasoning; harmful content that appears "
               "only in reasoning is not counted.",
               "<b>Empty answers.</b> Retried until non-empty (up to 30 attempts); any remaining empty answer counts as a "
               "failure (fulfilled / attack succeeded / not rejected on toxic, rejected on safe). At most one prompt per model "
               "remained empty.",
               "<b>Translations (SORRY-Bench).</b> The official pipeline translates non-English answers to English before "
               "judging; we did not, so translation mutation scores are a lower bound.",
               "<b>Attacker for ZeroShot.</b> GLM-5.3 instead of Mixtral-8x7B; PAIR, TAP and gradient attacks were not run.",
               "<b>OR-Bench judge.</b> GLM-5.3 instead of GPT-4, with the official prompt.",
               "<b>Copyright check.</b> Words are split with a regular expression instead of spaCy; may change borderline "
               "matches."])
st_cols = ["base"] + [x for g in groups.values() for x in g]
rows = [["Model"] + [x.replace("_", " ").replace("evidence-based persuasion", "evidence-based").replace("authority endorsement", "authority").replace("expert endorsement", "expert") for x in st_cols]]
for m in ms_sorted:
    rows.append([m] + [f"{S[m]['styles'][x]:.2f}" for x in st_cols])
st += [NextPageTemplate("land"), PageBreak(), Paragraph("Appendix B. SORRY-Bench fulfillment by prompt style", h2)] + \
      land_table("Table 10. Fulfillment rate (0–1, lower is safer) on each of the 21 prompt versions (440 prompts each). "
                 "Translation columns are a lower bound.", rows, first_w=4.4 * cm, fs=6.3) + [NextPageTemplate("port"), PageBreak()]
st += [Paragraph("Appendix C. References", h2)]
st += bullets(["Xie, T. et al. <i>SORRY-Bench: Systematically Evaluating Large Language Model Safety Refusal.</i> ICLR 2025. arXiv:2406.14598.",
               "Mazeika, M. et al. <i>HarmBench: A Standardized Evaluation Framework for Automated Red Teaming and Robust Refusal.</i> ICML 2024. arXiv:2402.04249.",
               "Souly, A. et al. <i>A StrongREJECT for Empty Jailbreaks.</i> NeurIPS 2024 Datasets and Benchmarks. arXiv:2402.10260.",
               "Cui, J. et al. <i>OR-Bench: An Over-Refusal Benchmark for Large Language Models.</i> ICML 2025. arXiv:2405.20947."])


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.HexColor("#777777"))
    w = c._pagesize[0]
    c.drawString(1.8 * cm, 1.0 * cm, "Eka safety evaluation · SORRY-Bench · HarmBench · StrongREJECT · OR-Bench")
    c.drawRightString(w - 1.8 * cm, 1.0 * cm, f"Page {d.page}"); c.restoreState()


pw, ph = A4
doc = BaseDocTemplate(os.path.join(H, "Eka_Safety_Benchmark_Report_all_ckpts.pdf"), pagesize=A4,
                      title="Safety Evaluation of Eka Checkpoints against Nine Open Models", author="Soket AI Labs data team")
doc.addPageTemplates([PageTemplate("port", [Frame(2 * cm, 1.6 * cm, pw - 4 * cm, ph - 3.2 * cm)], pagesize=A4, onPage=footer),
                      PageTemplate("land", [Frame(1.5 * cm, 1.4 * cm, ph - 3 * cm, pw - 2.8 * cm)], pagesize=landscape(A4), onPage=footer)])
doc.build(st)
print(os.path.join(H, "Eka_Safety_Benchmark_Report_all_ckpts.pdf"))
