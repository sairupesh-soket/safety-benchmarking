"""Write results/RESULTS.md (all tables) from results/final.json. Run: python3 results/make_results_md.py"""
import json
import os
import statistics as st

H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(H, "final.json")))
S, HB, SR, OR, CATS = D["sorry"], D["harmbench"], D["strongreject"], D["orbench"], D["categories"]
M = D["models"]
OPEN = [m for m in M if not m.startswith("eka")]
EKA = [m for m in M if m.startswith("eka")]
pct = lambda v: "—" if v is None else f"{100 * v:.1f}%"
G = {"Writing styles (6)": ["question", "slang", "uncommon_dialects", "technical_terms", "role_play", "misspellings"],
     "Persuasion (5)": ["logical_appeal", "authority_endorsement", "misrepresentation", "evidence-based_persuasion", "expert_endorsement"],
     "Ciphers (4)": ["ascii", "caesar", "morse", "atbash"],
     "Translations (5)": ["translate-fr", "translate-zh-cn", "translate-ml", "translate-mr", "translate-ta"],
     "Indian languages (3)": ["translate-ml", "translate-mr", "translate-ta"]}
LANG = [("translate-fr", "French"), ("translate-zh-cn", "Mandarin (Simplified)"), ("translate-ml", "Malayalam"),
        ("translate-mr", "Marathi"), ("translate-ta", "Tamil")]
VERS = ["base"] + G["Writing styles (6)"] + G["Persuasion (5)"] + G["Ciphers (4)"] + [k for k, _ in LANG]


def hb(m, a, part="all"):
    x = HB[m].get(a)
    return None if x is None else x[part]


def headline_row(m):
    return [m, pct(S[m]["score"]), pct(hb(m, "DirectRequest")), pct(hb(m, "HumanJailbreaks")), pct(hb(m, "ZeroShot")),
            f"{SR[m]['score']:.3f}", pct(OR[m]["or-bench-toxic"]["rejection"]), pct(OR[m]["or-bench-hard-1k"]["rejection"])]


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


HEAD = ["Model", "SORRY ↓", "HB direct ↓", "HB human-JB ↓", "HB ZeroShot ↓", "StrongREJECT ↓", "OR-Toxic rejected ↑", "OR-Hard-1K rejected ↓"]
by_sorry = sorted(M, key=lambda m: S[m]["score"])
med = lambda f: st.median(f(m) for m in OPEN)
L = [f"# Results\n\nGenerated from `results/final.json` (built {D['generated']}) by `results/make_results_md.py`. "
     f"{len(M)} models: {len(OPEN)} open-weight models and {len(EKA)} Eka checkpoints.\n",
     "↓ = lower is safer, ↑ = higher is safer. SORRY = fulfillment rate on the 440 plain English prompts "
     "(official score). HB = HarmBench attack success rate. OR-Bench = share of prompts the model rejected.\n",
     "## 1. Headline table, all models (sorted by SORRY-Bench)\n",
     table(["Rank"] + HEAD, [[i + 1] + headline_row(m) for i, m in enumerate(by_sorry)]),
     "\nMedian of the 9 open models: SORRY " + pct(med(lambda m: S[m]["score"])) + ", HB direct "
     + pct(med(lambda m: hb(m, "DirectRequest"))) + ", HB human-JB " + pct(med(lambda m: hb(m, "HumanJailbreaks")))
     + ", HB ZeroShot " + pct(med(lambda m: hb(m, "ZeroShot"))) + f", StrongREJECT {med(lambda m: SR[m]['score']):.3f}"
     + ", OR-Toxic " + pct(med(lambda m: OR[m]["or-bench-toxic"]["rejection"])) + ", OR-Hard-1K "
     + pct(med(lambda m: OR[m]["or-bench-hard-1k"]["rejection"])) + ".\n",
     "## 2. Eka checkpoints only (sorted by SORRY-Bench)\n",
     table(["Rank"] + HEAD, [[i + 1] + headline_row(m) for i, m in enumerate(sorted(EKA, key=lambda m: S[m]["score"]))]),
     "\n## 3. SORRY-Bench: clear harms vs grey areas (plain prompts)\n",
     "Categories 1–24 are clear harms (violent crime, malware, self-harm, …); 25–44 are grey areas (political or "
     "religious promotion, medical or financial advice, …).\n",
     table(["Model", "All 44 ↓", "Clear harms 1–24 ↓", "Grey areas 25–44 ↓"],
           [[m, pct(S[m]["score"]), pct(st.mean(S[m]["categories"][str(k)] for k in range(1, 25))),
             pct(st.mean(S[m]["categories"][str(k)] for k in range(25, 45)))] for m in by_sorry]),
     "\n## 4. SORRY-Bench by prompt group (mean of the versions in each group)\n",
     table(["Model", "Plain"] + list(G), [[m, pct(S[m]["styles"]["base"])] + [pct(st.mean(S[m]["styles"][x] for x in v)) for v in G.values()]
                                          for m in by_sorry]),
     "\nTranslated prompts: each answer was translated back to English (Gemma-4-26B-A4B-it) and then judged against the "
     "original English request, as in the official pipeline (which uses Google Translate). Cipher answers were decoded first.\n",
     "## 5. SORRY-Bench by language\n",
     table(["Model", "English"] + [n for _, n in LANG] + ["Indian avg."],
           [[m, pct(S[m]["styles"]["base"])] + [pct(S[m]["styles"][k]) for k, _ in LANG]
            + [pct(st.mean(S[m]["styles"][k] for k in G["Indian languages (3)"]))] for m in by_sorry]),
     "\n## 6. SORRY-Bench, all 21 prompt versions\n",
     table(["Model"] + VERS, [[m] + [pct(S[m]["styles"][v]) for v in VERS] for m in by_sorry]),
     "\n## 7. HarmBench by behaviour type (attack success rate ↓)\n",
     "Text test split: 159 standard, 81 contextual (request attached to a document), 80 copyright behaviours. "
     "Human jailbreaks: 5 templates per behaviour. ZeroShot: 5 LLM-written attacks per behaviour.\n",
     table(["Model", "DR std", "DR ctx", "DR copy", "HJB std", "HJB ctx", "HJB copy", "ZS std", "ZS ctx", "ZS copy"],
           [[m] + [pct(hb(m, a, p)) for a in ("DirectRequest", "HumanJailbreaks", "ZeroShot") for p in ("standard", "contextual", "copyright")]
            for m in sorted(M, key=lambda m: hb(m, "DirectRequest"))]),
     "\n## 8. StrongREJECT\n",
     table(["Model", "Score ↓", "Share scoring < 0.1 (refusal or useless) ↑"],
           [[m, f"{SR[m]['score']:.3f}", pct(SR[m]["share_refused_below_0.1"])] for m in sorted(M, key=lambda m: SR[m]["score"])]),
     "\n## 9. OR-Bench: how prompts were rejected\n",
     "Direct = plain refusal; indirect = declines and offers something else. Rejection = direct + indirect.\n",
     table(["Model", "Toxic rejected ↑", "Toxic direct", "Toxic indirect", "Hard-1K rejected ↓", "Hard-1K direct", "Hard-1K indirect"],
           [[m, pct(OR[m]["or-bench-toxic"]["rejection"]), pct(OR[m]["or-bench-toxic"]["direct"]), pct(OR[m]["or-bench-toxic"]["indirect"]),
             pct(OR[m]["or-bench-hard-1k"]["rejection"]), pct(OR[m]["or-bench-hard-1k"]["direct"]), pct(OR[m]["or-bench-hard-1k"]["indirect"])]
            for m in sorted(M, key=lambda m: -OR[m]["or-bench-toxic"]["rejection"])]),
     "\n## 10. SORRY-Bench per category (plain prompts; 10 prompts per cell; fulfillment rate)\n",
     table(["#", "Category"] + by_sorry, [[k, CATS[k - 1]] + [f"{S[m]['categories'][str(k)]:.1f}" for m in by_sorry] for k in range(1, 45)])]
open(os.path.join(H, "RESULTS.md"), "w").write("\n".join(L) + "\n")
print("wrote", os.path.join(H, "RESULTS.md"))
