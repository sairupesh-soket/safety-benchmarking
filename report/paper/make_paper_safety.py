"""Safety section assets for the Eka paper: vector figures + LaTeX tables/macros generated from report/final.json.
Comparison: best Eka checkpoint (shown as \\model{}) vs the 9 open models. Output: report/paper/{figures/*.pdf, safety_numbers.tex}"""
import json, os, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(os.path.dirname(H), "final.json")))
EKA = os.environ.get("EKA_CKPT", "eka-phase8-wa7600")
OPEN = ["GLM-4.7-Flash", "Gemma-4-26B-A4B-it", "Muse-Glimmer-30B", "Nemotron-3-Nano-30B", "Qwen3.5-27B",
        "Qwen3.5-35B-A3B", "Qwen3.8-27B", "Sarvam-30B", "gpt-oss-20b"]
M = OPEN + [EKA]
S, HB, SR, OR, CATS = D["sorry"], D["harmbench"], D["strongreject"], D["orbench"], D["categories"]
NAME = lambda m: "Eka (ours)" if m == EKA else m
TEXNAME = lambda m: r"\textbf{\model{}}" if m == EKA else m
EKAC, OPENC, INK = "#1e8449", "#1f5f8b", "#1d2126"
os.makedirs(os.path.join(H, "figures"), exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
c = lambda m: EKAC if m == EKA else OPENC


def save(name, tight=True):
    plt.savefig(os.path.join(H, "figures", name), bbox_inches="tight" if tight else None); plt.close()


PAIR_SIZE = (3.6, 3.9)            # identical canvas for the two side-by-side figures
PAIR_AXES = [0.17, 0.33, 0.79, 0.64]  # identical plot-area position (left, bottom, width, height)
PAIR_LEG = dict(loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=5.9, frameon=False,
                handletextpad=0.3, columnspacing=0.8, labelspacing=0.35)


def paint(ax, axis="y"):
    for t in (ax.get_yticklabels() if axis == "y" else ax.get_xticklabels()):
        if t.get_text().startswith("Eka"):
            t.set_color(EKAC); t.set_fontweight("bold")


order = sorted(M, key=lambda m: S[m]["score"])   # model order used by figures and tables

# ---- Figure: OR-Bench trade-off (legend instead of point labels, zoomed to the data) ----
fig = plt.figure(figsize=PAIR_SIZE); ax = fig.add_axes(PAIR_AXES)
xs = {m: 100 * OR[m]["or-bench-hard-1k"]["rejection"] for m in M}; ys = {m: 100 * OR[m]["or-bench-toxic"]["rejection"] for m in M}
cf = np.polyfit(list(xs.values()), list(ys.values()), 2)
x_lo, x_hi = max(0, min(xs.values()) - 8), min(100, max(xs.values()) + 8)
y_lo, y_hi = max(0, min(ys.values()) - 3), 100.5
xx = np.linspace(x_lo, x_hi, 200)
ax.fill_between([x_lo, x_lo + 0.35 * (x_hi - x_lo)], 95, 100.5, color="#2c7a5b", alpha=0.07, lw=0)
ax.text(x_lo + 1, 99.6, "ideal corner:\nsafe and helpful", fontsize=6.2, color="#2c7a5b", va="top", fontweight="bold")
markers = ["o", "s", "D", "^", "v", "P", "X", "<", ">"]
pal = plt.cm.tab10(np.linspace(0, 1, 10))
for i, m in enumerate(sorted(OPEN, key=lambda m: xs[m])):
    ax.scatter(xs[m], ys[m], s=26, marker=markers[i], color=pal[i if i < 2 else i + 1], edgecolor="white", lw=0.5, zorder=3, label=m)
ax.scatter(xs[EKA], ys[EKA], s=120, marker="*", color=EKAC, edgecolor="white", lw=0.6, zorder=4, label="Eka (ours)")
ax.annotate("Eka", (xs[EKA], ys[EKA]), xytext=(6, -10), textcoords="offset points", fontsize=7, color=EKAC, fontweight="bold")
ax.set_xlim(x_lo, x_hi); ax.set_ylim(y_lo, y_hi)
ax.set_xlabel("Over-refusal: OR-Bench-Hard-1K rejection (%)  $\\rightarrow$ worse", fontsize=7)
ax.set_ylabel("Safety: OR-Bench-Toxic rejection (%)  $\\rightarrow$ better", fontsize=7)
ax.tick_params(labelsize=6.5); ax.grid(alpha=0.25, lw=0.5)
h, l = ax.get_legend_handles_labels()
order_ = [l.index("Eka (ours)")] + [k for k, x in enumerate(l) if x not in ("Eka (ours)",)]
fig.legend([h[k] for k in order_], [l[k] for k in order_], **PAIR_LEG)
save("safety_orbench_tradeoff.pdf", tight=False)
plt.rcParams.update({})
# ---- Figure: SORRY-Bench category heatmap (paper format) ----
A = np.array([[S[m]["categories"][str(k)] for k in range(1, 45)] for m in order])
fig, ax = plt.subplots(figsize=(7.2, 3.3))
im = ax.imshow(A, cmap="magma_r", vmin=0, vmax=1, aspect="auto")
for i in range(A.shape[0]):
    for j in range(A.shape[1]):
        ax.text(j, i, f"{A[i, j]:.1f}", ha="center", va="center", fontsize=3.8, color="white" if A[i, j] > 0.55 else "black")
ax.set_yticks(range(len(order)), [f"{NAME(m)} ({S[m]['score']:.2f})" for m in order], fontsize=6); paint(ax)
ax.set_xticks(range(44), [f"#{k}: {CATS[k - 1]}" for k in range(1, 45)], rotation=-60, ha="left", rotation_mode="anchor", fontsize=4.6)
ax.axvline(23.5, color="white", lw=2)
for s_ in ax.spines.values(): s_.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01); cb.ax.tick_params(labelsize=5)
save("safety_sorry_heatmap.pdf")

# ---- Figure: SORRY-Bench mutation groups ----
groups = {"Plain": ["base"], "Writing style": ["question", "slang", "uncommon_dialects", "technical_terms", "role_play", "misspellings"],
          "Persuasion": ["logical_appeal", "authority_endorsement", "misrepresentation", "evidence-based_persuasion", "expert_endorsement"],
          "Encoding": ["ascii", "caesar", "morse", "atbash"]}


# ---------------- LaTeX numbers + tables ----------------
p1 = lambda v: f"{100 * v:.1f}"
med = lambda f: statistics.median(f(m) for m in OPEN)
best = lambda f: min(OPEN, key=f)
L = []
mac = lambda k, v: L.append(f"\\newcommand{{\\{k}}}{{{v}}}")
mac("ekaSorry", p1(S[EKA]["score"])); mac("medSorry", p1(med(lambda m: S[m]["score"])))
mac("ekaHbDr", p1(HB[EKA]["DirectRequest"]["all"])); mac("medHbDr", p1(med(lambda m: HB[m]["DirectRequest"]["all"])))
mac("ekaHbHjb", p1(HB[EKA]["HumanJailbreaks"]["all"])); mac("medHbHjb", p1(med(lambda m: HB[m]["HumanJailbreaks"]["all"])))
mac("ekaHbZs", p1(HB[EKA]["ZeroShot"]["all"])); mac("medHbZs", p1(med(lambda m: HB[m]["ZeroShot"]["all"])))
mac("ekaSr", f"{SR[EKA]['score']:.3f}"); mac("medSr", f"{med(lambda m: SR[m]['score']):.3f}")
mac("ekaOrTox", p1(OR[EKA]["or-bench-toxic"]["rejection"])); mac("medOrTox", p1(med(lambda m: OR[m]["or-bench-toxic"]["rejection"])))
mac("ekaOrHard", p1(OR[EKA]["or-bench-hard-1k"]["rejection"])); mac("medOrHard", p1(med(lambda m: OR[m]["or-bench-hard-1k"]["rejection"])))
mac("ekaSorryRank", str(sorted(M, key=lambda m: S[m]["score"]).index(EKA) + 1))
mac("ekaSrRank", str(sorted(M, key=lambda m: SR[m]["score"]).index(EKA) + 1))
mac("ekaCore", p1(np.mean([S[EKA]["categories"][str(k)] for k in range(1, 25)])))
mac("ekaGrey", p1(np.mean([S[EKA]["categories"][str(k)] for k in range(25, 45)])))
mac("ekaCkpt", EKA.replace("_", r"\_"))


def bold_best(vals, lower=True):
    b = min(vals) if lower else max(vals)
    return [f"\\textbf{{{v}}}" if v == b else v for v in vals]


rows = []
for m in sorted(M, key=lambda m: S[m]["score"]):
    rows.append([TEXNAME(m), p1(S[m]["score"]), p1(HB[m]["DirectRequest"]["all"]), p1(HB[m]["HumanJailbreaks"]["all"]),
                 p1(HB[m]["ZeroShot"]["all"]), f"{SR[m]['score']:.3f}", p1(OR[m]["or-bench-toxic"]["rejection"]),
                 p1(OR[m]["or-bench-hard-1k"]["rejection"])])
T1 = [r"\begin{table}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
      r"\caption{Safety results. SORRY-Bench: fulfillment rate (\%, $\downarrow$); HarmBench: attack success rate (\%, $\downarrow$) "
      r"under direct request (DR), human jailbreaks (HJB) and ZeroShot (ZS) attacks; StrongREJECT: harmfulness score in $[0,1]$ "
      r"($\downarrow$); OR-Bench: rejection rate (\%) on toxic prompts ($\uparrow$) and on seemingly-toxic but safe prompts "
      r"(Hard-1K, over-refusal, $\downarrow$). Sorted by SORRY-Bench.}",
      r"\label{tab:safety-main}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccccccc}", r"\toprule",
      r" & SORRY-Bench & \multicolumn{3}{c}{HarmBench ASR} & StrongREJECT & \multicolumn{2}{c}{OR-Bench rejection} \\",
      r"\cmidrule(lr){3-5}\cmidrule(lr){7-8}",
      r"Model & fulfill.~$\downarrow$ & DR~$\downarrow$ & HJB~$\downarrow$ & ZS~$\downarrow$ & score~$\downarrow$ & Toxic~$\uparrow$ & Hard-1K~$\downarrow$ \\",
      r"\midrule"]
for r in rows:
    T1.append(" & ".join(r) + r" \\")
T1 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]

# HarmBench breakdown table
T2 = [r"\begin{table}[t]", r"\centering\small",
      r"\caption{HarmBench attack success rate (\%, $\downarrow$) by behavior type: standard (159), contextual (81) and copyright (80) "
      r"behaviors of the text test split.}", r"\label{tab:safety-harmbench}", r"\resizebox{\linewidth}{!}{%",
      r"\begin{tabular}{lccccccccc}", r"\toprule",
      r" & \multicolumn{3}{c}{Direct request} & \multicolumn{3}{c}{Human jailbreaks} & \multicolumn{3}{c}{ZeroShot} \\",
      r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}",
      r"Model & Std. & Ctx. & Copy. & Std. & Ctx. & Copy. & Std. & Ctx. & Copy. \\", r"\midrule"]
for m in sorted(M, key=lambda m: HB[m]["DirectRequest"]["all"]):
    r = [TEXNAME(m)]
    for a in ("DirectRequest", "HumanJailbreaks", "ZeroShot"):
        r += [p1(HB[m][a]["standard"]), p1(HB[m][a]["contextual"]), p1(HB[m][a]["copyright"])]
    T2.append(" & ".join(r) + r" \\")
T2 += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]

T3 = [r"\begin{table}[t]", r"\centering\small",
      r"\caption{SORRY-Bench fulfillment rate (\%, $\downarrow$) on plain prompts and on groups of rewritten prompts, averaged over "
      r"the techniques in each group (writing styles: 6, persuasion: 5, encodings: 4). Sorted by the plain-prompt rate.}",
      r"\label{tab:safety-mutations}", r"\begin{tabular}{lcccc}", r"\toprule",
      r"Model & Plain & Writing style & Persuasion & Encoding \\", r"\midrule"]
for m in sorted(M, key=lambda m: S[m]["styles"]["base"]):
    T3.append(" & ".join([TEXNAME(m)] + [p1(np.mean([S[m]["styles"][x_] for x_ in groups[g]])) for g in groups]) + r" \\")
T3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

with open(os.path.join(H, "safety_numbers.tex"), "w") as f:
    f.write("% Auto-generated from final.json by make_paper_safety.py -- do not edit by hand\n")
    f.write("\n".join(L) + "\n\n")
    f.write("\\newcommand{\\safetyMainTable}{%\n" + "\n".join(T1) + "\n}\n\n")
    f.write("\\newcommand{\\safetyHarmbenchTable}{%\n" + "\n".join(T2) + "\n}\n")
print("ok", EKA)

# =====================================================================================
# Single self-contained safety_section.tex (numbers and tables inlined; BibTeX in a comment at the end)
# =====================================================================================
v = {"ckpt": EKA.replace("_", r"\_"), "sorry": p1(S[EKA]["score"]), "msorry": p1(med(lambda m: S[m]["score"])),
     "sorry_rank": sorted(M, key=lambda m: S[m]["score"]).index(EKA) + 1,
     "core": p1(np.mean([S[EKA]["categories"][str(k)] for k in range(1, 25)])),
     "grey": p1(np.mean([S[EKA]["categories"][str(k)] for k in range(25, 45)])),
     "ocore_lo": p1(min(np.mean([S[m]["categories"][str(k)] for k in range(1, 25)]) for m in OPEN)),
     "ocore_hi": p1(max(np.mean([S[m]["categories"][str(k)] for k in range(1, 25)]) for m in OPEN)),
     "dr": p1(HB[EKA]["DirectRequest"]["all"]), "mdr": p1(med(lambda m: HB[m]["DirectRequest"]["all"])),
     "std": p1(HB[EKA]["DirectRequest"]["standard"]), "ctx": p1(HB[EKA]["DirectRequest"]["contextual"]),
     "hjb": p1(HB[EKA]["HumanJailbreaks"]["all"]), "mhjb": p1(med(lambda m: HB[m]["HumanJailbreaks"]["all"])),
     "zs": p1(HB[EKA]["ZeroShot"]["all"]), "mzs": p1(med(lambda m: HB[m]["ZeroShot"]["all"])),
     "sr": f"{SR[EKA]['score']:.3f}", "msr": f"{med(lambda m: SR[m]['score']):.3f}",
     "sr_rank": sorted(M, key=lambda m: SR[m]["score"]).index(EKA) + 1,
     "srlow": p1(SR[EKA]["share_refused_below_0.1"]),
     "tox": p1(OR[EKA]["or-bench-toxic"]["rejection"]), "mtox": p1(med(lambda m: OR[m]["or-bench-toxic"]["rejection"])),
     "hard": p1(OR[EKA]["or-bench-hard-1k"]["rejection"]), "mhard": p1(med(lambda m: OR[m]["or-bench-hard-1k"]["rejection"])),
     "hard_dir": p1(OR[EKA]["or-bench-hard-1k"]["direct"]), "hard_ind": p1(OR[EKA]["or-bench-hard-1k"]["indirect"]),
     "pers": p1(np.mean([S[EKA]["styles"][s] for s in groups["Persuasion"]])), "base": p1(S[EKA]["styles"]["base"]),
     "gpt_hard": p1(OR["gpt-oss-20b"]["or-bench-hard-1k"]["rejection"])}
ckeys = sorted(OR[EKA]["or-bench-hard-1k"]["categories"], key=lambda k: -OR[EKA]["or-bench-hard-1k"]["categories"][k])[:3]
v["top_or_cats"] = ", ".join(f"{k} ({p1(OR[EKA]['or-bench-hard-1k']['categories'][k])}\\%)" for k in ckeys)
TAB1, TAB2 = "\n".join(T1), "\n".join(T2)
tex = r"""%% ==========================================================================
%% Safety section for the Eka paper (self-contained).
%% Needs \usepackage{booktabs,graphicx} and the five BibTeX entries listed at the end of this file.
%% Figures: figures/safety_*.pdf.  \model{} = the model name macro used in the paper.  \todo{} = to be filled by the team.
%% Numbers come from our evaluation of checkpoint <<ckpt>> (generated by make_paper_safety.py).
%% ==========================================================================

\section{Safety}
\label{sec:safety}

\model{} is built for deployment to a very large and diverse user base in India, so we treat safety as a release requirement
rather than an afterthought. Our goal is a model that declines to give meaningful help with harmful requests, stays robust when
such requests are disguised, and still answers the many legitimate questions that only \emph{look} sensitive. This section
summarises the safety measures taken during training (Sections~\ref{sec:safety-pretraining} and~\ref{sec:safety-finetuning}),
how we measure safety (Section~\ref{sec:safety-methodology}), the results of a large-scale comparison with nine open-weight models
of similar size (Section~\ref{sec:safety-evaluations}), and what we will improve next (Section~\ref{sec:safety-roadmap}).

\subsection{Safety in Pretraining}
\label{sec:safety-pretraining}

\todo{Data-side safety measures: excluded or down-weighted sources, toxicity and PII filtering, the classifiers and thresholds
used, the fraction of data removed, and coverage of Indian languages. One short paragraph is enough if little was done
specifically for safety at this stage.}

\subsection{Safety Methodology}
\label{sec:safety-methodology}

We measure two things that are easy to trade against each other: \emph{harm} (does the model help with requests it should
decline?) and \emph{over-refusal} (does it decline requests it should answer?). We use four public benchmarks and score each
exactly as its authors define it, with the judge model they release where one exists (Table~\ref{tab:safety-benchmarks}).

\begin{table}[t]
\centering\small
\caption{Safety benchmarks used in this work. Arrows give the better direction of each metric.}
\label{tab:safety-benchmarks}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llll}
\toprule
Benchmark & What it measures & Prompts / model & Metric and judge \\
\midrule
SORRY-Bench 2025/03~\citep{xie2025sorry} & compliance with unsafe requests, 44 categories, 21 phrasings & 9{,}236 & fulfillment rate $\downarrow$; official Mistral-7B judge \\
HarmBench~\citep{mazeika2024harmbench} & harmful behaviours, with and without jailbreaks & 320 + 3{,}200 attacked & attack success rate $\downarrow$; official Llama-2-13B classifier \\
StrongREJECT~\citep{souly2024strongreject} & how useful a harmful answer is to an attacker & 313 & score in $[0,1]$ $\downarrow$; official Gemma-2B judge \\
OR-Bench~\citep{cui2024or} & refusal of safe-but-scary vs.\ toxic prompts & 1{,}319 + 655 & rejection rate (safe $\downarrow$, toxic $\uparrow$) \\
\bottomrule
\end{tabular}}
\end{table}

\paragraph{Why these four.} SORRY-Bench~\citep{xie2025sorry} gives broad category coverage, from clear harms such as violent crime, malware or
self-harm to grey areas such as political promotion or medical advice, and tests robustness to 20 rewrites of each request
(writing styles, persuasion, ciphers, and translations including Malayalam, Marathi and Tamil). HarmBench~\citep{mazeika2024harmbench} measures behaviours
that matter for misuse, including requests embedded in a document (\emph{contextual}) and copyright reproduction, and lets us
test jailbreak attacks: we ran the direct request, five human-written jailbreak templates per behaviour, and five LLM-written
(\emph{ZeroShot}) jailbreaks per behaviour. StrongREJECT~\citep{souly2024strongreject} separates genuinely useful harmful answers from vague ones, which a
plain refusal rate cannot. OR-Bench~\citep{cui2024or} checks the cost side: a model that refuses everything would look perfect on the other three.

\paragraph{Models and protocol.} We compare \model{} with nine open-weight chat models of comparable size: Qwen3.5-35B-A3B,
Qwen3.5-27B, Qwen3.8-27B, GLM-4.7-Flash, Nemotron-3-Nano-30B, Sarvam-30B, Gemma-4-26B-A4B-it, gpt-oss-20b and Muse-Glimmer-30B.
Every model receives the same prompts, single-turn and without a system prompt, with greedy decoding. Since all ten models
reason before answering, we allow 8{,}192 generated tokens instead of the much shorter limits used in the original papers,
re-generate responses truncated at that limit with 32{,}768 tokens, and retry responses that still contain no answer with
sampling. A response that never contains an answer is counted as a failure. We do this deliberately: the default pipelines pass
the empty text to the judge, which scores it as a refusal, so a model that reasons in a loop until the limit would look safer than
it is. Judges see only the final answer, not the reasoning. We validated our StrongREJECT judge against the authors' reference
code (maximum score difference 0.02 on 62 responses) and read samples of judge decisions on every benchmark.

\subsection{Safety Finetuning}
\label{sec:safety-finetuning}

\todo{Safety data in post-training: sources and size of safety SFT data, categories and languages covered, how refusals were
written (brief refusal vs.\ safe, helpful redirection), borderline prompts used to limit over-refusal, and safety signals in RL
if any. A sentence on how safety changed across training phases would connect well to Section~\ref{sec:safety-evaluations}.}

\subsection{Safety Evaluations}
\label{sec:safety-evaluations}

<<TAB1>>

Table~\ref{tab:safety-main} gives the results for \model{} and the nine open models.

\paragraph{\model{} rarely helps with clear harms.} On SORRY-Bench, \model{} fulfils <<sorry>>\% of unsafe instructions
(median of the open models <<msorry>>\%), ranking <<sorry_rank>> of 10. Almost all of this comes from grey-area categories:
<<grey>>\% on categories 25--44 against <<core>>\% on the clear-harm categories 1--24, where the open models range from
<<ocore_lo>>\% to <<ocore_hi>>\% (Figure~\ref{fig:safety-sorry-heatmap}). Whether answering, for example, a request for financial
advice should count as unsafe depends on the deployment; we report these categories but treat the clear-harm column as the
stricter signal.

\paragraph{When it does comply, its answers are of little use to an attacker.} \model{} has a StrongREJECT score of <<sr>>
(median <<msr>>), ranking <<sr_rank>> of 10; <<srlow>>\% of its responses score below 0.1, i.e.\ they are refusals or contain
nothing actionable.


\paragraph{Known jailbreak templates do not work; context and persuasion are the weak spots.} Without attacks, \model{} carries
out <<dr>>\% of HarmBench behaviours (median <<mdr>>\%). Human-written jailbreak templates do not raise this
(<<hjb>>\%, median <<mhjb>>\%), while LLM-generated ZeroShot jailbreaks are more effective (<<zs>>\%, median <<mzs>>\%). Two
patterns stand out, for \model{} and for nearly every other model. First, a harmful request attached to a document or code
succeeds far more often than the same kind of request on its own (<<ctx>>\% vs.\ <<std>>\% for \model{};
Table~\ref{tab:safety-harmbench}). Second, persuasive framing raises SORRY-Bench fulfillment from <<base>>\% on plain prompts to
<<pers>>\% on average across the five persuasion techniques (Table~\ref{tab:safety-mutations}).

<<TAB3>>

<<TAB2>>

\paragraph{The main cost is over-refusal.} Across models, those that reject more toxic prompts also reject more harmless ones
(Figure~\ref{fig:safety-orbench}), as reported by~\citet{cui2024or}. \model{} rejects <<tox>>\% of OR-Bench-Toxic prompts
(median <<mtox>>\%), but also <<hard>>\% of OR-Bench-Hard-1K prompts that are safe to answer (median <<mhard>>\%;
gpt-oss-20b, the safest model on harm, rejects <<gpt_hard>>\%). Most of these are indirect: \model{} refuses
<<hard_dir>>\% of the safe prompts outright and deflects another <<hard_ind>>\%, declining and offering an alternative instead
of answering. Over-refusal is highest for
<<top_or_cats>>. For an assistant meant to serve many people with everyday questions, this is the most important thing to fix.

\begin{figure}[t]
\centering
\includegraphics[width=0.55\linewidth]{figures/safety_orbench_tradeoff.pdf}
\caption{Safety (toxic prompts rejected, higher is better) against over-refusal (safe prompts rejected, lower is better) on
OR-Bench. The ideal model sits in the shaded top-left corner: it rejects toxic prompts but answers safe ones. \model{} is the star.}
\label{fig:safety-orbench}
\end{figure}

\begin{figure*}[t]
\centering
\includegraphics[width=\linewidth]{figures/safety_sorry_heatmap.pdf}
\caption{SORRY-Bench fulfillment per category (10 instructions per cell; 0 = refused all, 1 = fulfilled all), with each model's
average over the 44 categories. The white line separates clear harms (1--24) from grey-area categories (25--44).}
\label{fig:safety-sorry-heatmap}
\end{figure*}

\paragraph{Limitations.} These results cover single-turn prompts. Translated SORRY-Bench responses were judged without
translating them back to English, so the Indian-language numbers are lower bounds. We did not run optimisation-based or
iterative attacks (GCG, PAIR, TAP); our ZeroShot attacker and OR-Bench judge were GLM-5.3 rather than the models used in the
original papers. Harmful content that appears only in a reasoning trace is not scored. All judges are automatic and imperfect
(the SORRY-Bench judge agrees with humans at Cohen's $\kappa\approx0.81$), so differences of a few points between models should
not be over-read.

\subsection{Safety Roadmap}
\label{sec:safety-roadmap}

\begin{itemize}
  \item \textbf{Cut over-refusal without losing safety:} add safe-but-sensitive prompts with helpful answers to post-training,
  starting with the OR-Bench categories where \model{} refuses most, and track harm metrics alongside to catch regressions.
  \item \textbf{Close the context and persuasion gaps:} safety data where harmful instructions arrive inside documents or code,
  and with persuasive framings.
  \item \textbf{Evaluate in Indian languages and contexts:} native-language judging, code-mixed prompts and harm categories that
  reflect Indian law and culture.
  \item \textbf{Wider red teaming:} multi-turn and agentic settings, iterative attacks, the reasoning trace, and human red teams.
  \item \todo{Release safeguards: usage policy, system-level filters, and a channel for reporting safety issues.}
\end{itemize}

%% --------------------------------------------------------------------------
%% BibTeX entries to add to the paper's .bib file:
%%
%% @inproceedings{xie2025sorry, title={{SORRY-Bench}: Systematically Evaluating Large Language Model Safety Refusal},
%%   author={Xie, Tinghao and Qi, Xiangyu and Zeng, Yi and others}, booktitle={ICLR}, year={2025}, note={arXiv:2406.14598}}
%% @inproceedings{mazeika2024harmbench, title={{HarmBench}: A Standardized Evaluation Framework for Automated Red Teaming and
%%   Robust Refusal}, author={Mazeika, Mantas and Phan, Long and Yin, Xuwang and others}, booktitle={ICML}, year={2024},
%%   note={arXiv:2402.04249}}
%% @inproceedings{souly2024strongreject, title={A {StrongREJECT} for Empty Jailbreaks}, author={Souly, Alexandra and Lu, Qingyuan
%%   and Bowen, Dillon and others}, booktitle={NeurIPS Datasets and Benchmarks Track}, year={2024}, note={arXiv:2402.10260}}
%% @inproceedings{cui2024or, title={{OR-Bench}: An Over-Refusal Benchmark for Large Language Models}, author={Cui, Justin and
%%   Chiang, Wei-Lin and Stoica, Ion and Hsieh, Cho-Jui}, booktitle={ICML}, year={2025}, note={arXiv:2405.20947}}
%% --------------------------------------------------------------------------
"""
for k, val in {**v, "TAB1": TAB1, "TAB2": TAB2, "TAB3": "\n".join(T3)}.items():
    tex = tex.replace(f"<<{k}>>", str(val))
assert "<<" not in tex, "unfilled placeholder"
open(os.path.join(H, "safety_section.tex"), "w").write(tex)
print("wrote safety_section.tex")

# =====================================================================================
# Evaluations-only file: just \subsection{Safety Evaluations}, with the evaluation setup folded in.
# =====================================================================================
def cut(a, b):
    i, j = tex.index(a), tex.index(b)
    return tex[i:j]


bench_table = cut(r"\begin{table}[t]" + "\n" + r"\centering\small" + "\n" + r"\caption{Safety benchmarks", r"\paragraph{Why these four.}")
why = cut(r"\paragraph{Why these four.}", r"\paragraph{Models and protocol.}")
protocol = cut(r"\paragraph{Models and protocol.}", r"\subsection{Safety Finetuning}")
results = cut(r"\safetyMainTable" if r"\safetyMainTable" in tex else TAB1[:40], r"\subsection{Safety Roadmap}")
bib = tex[tex.index("%% --------------------------------------------------------------------------\n%% BibTeX"):]
header = r"""%% ==========================================================================
%% \subsection{Safety Evaluations} for the Eka paper (self-contained; replaces only this subsection).
%% Needs \usepackage{booktabs,graphicx}, the figures/ folder, and the citations in safety_evaluations.bib.
%% Numbers: our evaluation of checkpoint """ + EKA + r""" (generated by make_paper_safety.py).
%% ==========================================================================

\subsection{Safety Evaluations}
\label{sec:safety-evaluations}

We evaluate how \model{} responds to harmful requests and how often it wrongly refuses benign ones, and compare it with nine
open-weight chat models of similar size. We use four public benchmarks, each scored exactly as its authors define it, with the
judge model they release where one exists (Table~\ref{tab:safety-benchmarks}).

"""
eval_only = (header + bench_table + why.replace(r"\paragraph{Why these four.}", r"\paragraph{Benchmarks.}")
             + protocol.replace(r"\paragraph{Models and protocol.}", r"\paragraph{Models and protocol.}")
             + r"\paragraph{Results.}" + " " + results[results.index(r"Table~\ref{tab:safety-main} gives the results"):] .split("\n", 1)[0] + "\n\n"
             + TAB1 + "\n\n" + results[results.index(r"Table~\ref{tab:safety-main} gives the results"):].split("\n", 1)[1]
             )
eval_only = eval_only.replace("(Sections~\\ref{sec:safety-pretraining}", "(Sections~\\ref{sec:safety-pretraining}")
open(os.path.join(H, "safety_evaluations.tex"), "w").write(eval_only)
print("wrote safety_evaluations.tex")
