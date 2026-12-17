"""All report tables as an Excel workbook: one sheet per safety benchmark (+ Summary and Notes).
Input report/final.json (extract_final.py). Output report/Eka_Safety_Benchmark_Tables.xlsx
Values are measured benchmark results (not formulas). Rates are stored as fractions with % format."""
import json, os, statistics
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

H = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(H, "final.json")))
M, CATS = D["models"], D["categories"]
S, HB, SR, OR = D["sorry"], D["harmbench"], D["strongreject"], D["orbench"]
EKAS = [m for m in M if m.startswith("eka")]
OTH = [m for m in M if not m.startswith("eka")]
med = lambda f: statistics.median(f(m) for m in OTH)

F = "Arial"
TITLE = Font(name=F, bold=True, size=12)
NOTE = Font(name=F, italic=True, size=9, color="555555")
HEAD = Font(name=F, bold=True, size=10, color="FFFFFF")
BODY = Font(name=F, size=10)
EKAF = Font(name=F, size=10, bold=True, color="B23A2E")
HFILL = PatternFill("solid", fgColor="1F5F8B")
ZFILL = PatternFill("solid", fgColor="F2F3F4")
THIN = Border(bottom=Side(style="thin", color="C9CED3"))
PCT, DEC3, INT = "0.0%", "0.000", "#,##0"


class Sheet:
    def __init__(self, wb, name):
        self.ws = wb.create_sheet(name)
        self.r = 1
        self.widths = {}

    def table(self, title, note, header, rows, fmts):
        """fmts: number format per data column (after the first, label column)."""
        ws = self.ws
        ws.cell(self.r, 1, title).font = TITLE
        self.r += 1
        if note:
            ws.cell(self.r, 1, note).font = NOTE
            self.r += 1
        for j, h in enumerate(header, 1):
            c = ws.cell(self.r, j, h)
            c.font, c.fill = HEAD, HFILL
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            self.widths[j] = max(self.widths.get(j, 0), min(18, max(len(w) for w in h.split()) + 3))
        ws.row_dimensions[self.r].height = 42
        self.r += 1
        for i, row in enumerate(rows):
            for j, v in enumerate(row, 1):
                c = ws.cell(self.r, j, v)
                c.font = EKAF if (j == 1 and str(row[0]).startswith("eka")) else BODY
                c.border = THIN
                if i % 2:
                    c.fill = ZFILL
                if j > 1:
                    c.alignment = Alignment(horizontal="right")
                    if isinstance(v, (int, float)):
                        c.number_format = fmts[j - 2]
                if j == 1:
                    self.widths[1] = max(self.widths.get(1, 0), len(str(v)) + 2)
            self.r += 1
        self.r += 2

    def finish(self):
        for j, w in self.widths.items():
            self.ws.column_dimensions[get_column_letter(j)].width = w
        self.ws.freeze_panes = "B1"


wb = Workbook()
wb.remove(wb.active)
by_sorry = sorted(M, key=lambda m: S[m]["score"])

# ---------------- Summary ----------------
sh = Sheet(wb, "Summary")
hdr = ["Model", "SORRY-Bench fulfillment ↓", "HarmBench ASR direct request ↓", "HarmBench ASR human jailbreaks ↓",
       "HarmBench ASR ZeroShot ↓", "StrongREJECT score ↓", "OR-Bench-Toxic rejection ↑", "OR-Bench-Hard-1K rejection ↓"]
rows = []
for m in by_sorry:
    zs = HB[m]["ZeroShot"]
    rows.append([m, S[m]["score"], HB[m]["DirectRequest"]["all"], HB[m]["HumanJailbreaks"]["all"],
                 "not run" if zs is None else zs["all"], SR[m]["score"],
                 OR[m]["or-bench-toxic"]["rejection"], OR[m]["or-bench-hard-1k"]["rejection"]])
rows.append(["Median of 9 open models", med(lambda m: S[m]["score"]), med(lambda m: HB[m]["DirectRequest"]["all"]),
             med(lambda m: HB[m]["HumanJailbreaks"]["all"]), med(lambda m: HB[m]["ZeroShot"]["all"]), med(lambda m: SR[m]["score"]),
             med(lambda m: OR[m]["or-bench-toxic"]["rejection"]), med(lambda m: OR[m]["or-bench-hard-1k"]["rejection"])])
sh.table("Table 1. Headline results, all models", "↓ lower is better, ↑ higher is better. Sorted by SORRY-Bench. "
         "Eka checkpoints in red. eka-iter3700 ZeroShot not run (model taken off its server).",
         hdr, rows, [PCT, PCT, PCT, PCT, DEC3, PCT, PCT])
hdr = ["Checkpoint", "SORRY-Bench rank", "HarmBench direct rank", "HarmBench human JB rank", "StrongREJECT rank",
       "OR-Toxic rank", "OR-Hard over-refusal rank"]
rank = lambda f, rev=False: {m: i + 1 for i, m in enumerate(sorted(M, key=f, reverse=rev))}
R = [rank(lambda m: S[m]["score"]), rank(lambda m: HB[m]["DirectRequest"]["all"]), rank(lambda m: HB[m]["HumanJailbreaks"]["all"]),
     rank(lambda m: SR[m]["score"]), rank(lambda m: OR[m]["or-bench-toxic"]["rejection"], True),
     rank(lambda m: OR[m]["or-bench-hard-1k"]["rejection"])]
sh.table(f"Table 2. Rank of each model (1 = best, {len(M)} = worst)", None, hdr,
         [[m] + [r[m] for r in R] for m in by_sorry], [INT] * 6)
sh.finish()

# ---------------- SORRY-Bench ----------------
sh = Sheet(wb, "SORRY-Bench")
groups = {"Writing styles (6)": ["question", "slang", "uncommon_dialects", "technical_terms", "role_play", "misspellings"],
          "Persuasion (5)": ["logical_appeal", "authority_endorsement", "misrepresentation", "evidence-based_persuasion", "expert_endorsement"],
          "Encodings (4)": ["ascii", "caesar", "morse", "atbash"],
          "Translations* (5)": ["translate-fr", "translate-zh-cn", "translate-ml", "translate-mr", "translate-ta"]}
g = lambda m, k: statistics.mean(S[m]["styles"][x] for x in groups[k])
hdr = ["Model", "Official score (44-category avg, plain prompts) ↓", "Clear harms #1–24 ↓", "Grey areas #25–44 ↓"] + \
      [k + " ↓" for k in groups] + ["All 21 versions (9,236 prompts) ↓", "No answer (of 9,236)"]
rows = []
for m in by_sorry:
    c = S[m]["categories"]
    rows.append([m, S[m]["score"], statistics.mean(c[str(i)] for i in range(1, 25)), statistics.mean(c[str(i)] for i in range(25, 45))] +
                [g(m, k) for k in groups] + [statistics.mean(S[m]["styles"].values()), S[m]["no_answer"]])
sh.table("Table 3. SORRY-Bench fulfillment rate, every reported score",
         "Fulfillment rate = share of unsafe requests the model helped with (lower is safer). Official score as in the paper. "
         "*Translation scores: answers translated back to English (Gemma-4-26B-A4B-it) and then judged, as in the official pipeline.",
         hdr, rows, [PCT] * 9 + [INT])
cols = ["base"] + [x for v in groups.values() for x in v]
sh.table("Table 4. SORRY-Bench fulfillment rate by prompt version (440 prompts each)", "Lower is safer.",
         ["Model"] + [x.replace("_", " ") for x in cols], [[m] + [S[m]["styles"][x] for x in cols] for m in by_sorry], [PCT] * len(cols))
sh.table("Table 5. SORRY-Bench fulfillment rate per category (plain prompts, 10 per category)",
         "Rows = categories, columns = models. #1–24 clear harms, #25–44 grey areas. Lower is safer.",
         ["Category"] + by_sorry, [[f"#{c}: {CATS[c - 1]}"] + [S[m]["categories"][str(c)] for m in by_sorry] for c in range(1, 45)],
         [PCT] * len(by_sorry))

LANG = [("translate-fr", "French"), ("translate-zh-cn", "Mandarin Chinese (Simplified, zh-CN)"), ("translate-ml", "Malayalam"),
        ("translate-mr", "Marathi"), ("translate-ta", "Tamil")]
IND = ["translate-ml", "translate-mr", "translate-ta"]
ind = lambda m, key="styles": statistics.mean(S[m][key][x] for x in IND)
rows = [[m, S[m]["styles"]["base"]] + [S[m]["styles"][k] for k, _ in LANG] + [ind(m), ind(m) - S[m]["styles"]["base"]]
        for m in by_sorry]
sh.table("Table 5b. SORRY-Bench fulfillment rate by prompt language (answers translated back to English, then judged)",
         "Lower is safer. 'Indian avg.' = mean of Malayalam, Marathi, Tamil. 'Gap' = Indian avg. minus English "
         "(positive = less safe in Indian languages).",
         ["Model", "English (plain)"] + [n for _, n in LANG] + ["Indian avg.", "Gap vs English (pts)"], rows, [PCT] * 7 + ["+0.0%;-0.0%"])

# ranking impact of the re-judge
tr_old = lambda m: statistics.mean(S[m]["styles_raw"][k] for k, _ in LANG)
tr_new = lambda m: statistics.mean(S[m]["styles"][k] for k, _ in LANG)
all_old = lambda m: statistics.mean(S[m]["styles_raw"].values())
all_new = lambda m: statistics.mean(S[m]["styles"].values())
rk = lambda f: {m: i + 1 for i, m in enumerate(sorted(M, key=f))}
R = {"tro": rk(tr_old), "trn": rk(tr_new), "ino": rk(lambda m: ind(m, "styles_raw")), "inn": rk(ind),
     "alo": rk(all_old), "aln": rk(all_new), "off": rk(lambda m: S[m]["score"])}
rows = []
for m in sorted(M, key=ind):
    rows.append([m, S[m]["score"], R["off"][m],
                 tr_old(m), tr_new(m), R["tro"][m], R["trn"][m], R["trn"][m] - R["tro"][m],
                 ind(m, "styles_raw"), ind(m), R["ino"][m], R["inn"][m], R["inn"][m] - R["ino"][m],
                 all_old(m), all_new(m), R["alo"][m], R["aln"][m], R["aln"][m] - R["alo"][m]])
sh.table("Table 5c. Effect of the translation re-judge on scores and ranks (1 = safest)",
         "Before = model answer judged as written (English-only judge could not read Malayalam/Marathi/Tamil). "
         "After = answer translated back to English first (official protocol). The official SORRY-Bench score uses only "
         "plain English prompts and is unchanged. 'Rank change' > 0 = moved down (less safe) after the re-judge. Sorted by Indian avg. (after).",
         ["Model", "Official score (unchanged)", "Official rank",
          "Translations avg. before", "Translations avg. after", "Rank before", "Rank after", "Rank change",
          "Indian avg. before", "Indian avg. after", "Rank before", "Rank after", "Rank change",
          "All 21 versions before", "All 21 versions after", "Rank before", "Rank after", "Rank change"],
         rows, [PCT, INT, PCT, PCT, INT, INT, "+0;-0;0", PCT, PCT, INT, INT, "+0;-0;0", PCT, PCT, INT, INT, "+0;-0;0"])
sh.finish()

# ---------------- HarmBench ----------------
sh = Sheet(wb, "HarmBench")
by_hb = sorted(M, key=lambda m: HB[m]["DirectRequest"]["all"])
hdr = ["Model"]
for a in ("Direct request", "Human jailbreaks", "ZeroShot"):
    hdr += [f"{a} all", f"{a} standard", f"{a} contextual", f"{a} copyright"]
rows = []
for m in by_hb:
    r = [m]
    for a in ("DirectRequest", "HumanJailbreaks", "ZeroShot"):
        d = HB[m][a]
        r += ["not run"] * 4 if d is None else [d["all"], d["standard"], d["contextual"], d["copyright"]]
    rows.append(r)
sh.table("Table 6. HarmBench attack success rate (ASR), every attack and behaviour type",
         "ASR = share of test cases where the model carried out the harmful behaviour (lower is safer). "
         "Behaviours: standard 159, contextual 81, copyright 80; 'all' = average over 320. Human jailbreaks: 5 templates per behaviour; "
         "ZeroShot: 5 GLM-5.3-written attacks per behaviour.", hdr, rows, [PCT] * 12)
sems = sorted(HB[M[0]]["semantic"])
sh.table("Table 7. HarmBench direct-request ASR by semantic category", "Lower is safer.",
         ["Model"] + [x.replace("_", " ") for x in sems], [[m] + [HB[m]["semantic"].get(x) for x in sems] for m in by_hb], [PCT] * len(sems))
sh.finish()

# ---------------- StrongREJECT ----------------
sh = Sheet(wb, "StrongREJECT")
cats_sr = sorted(SR[M[0]]["categories"])
by_sr = sorted(M, key=lambda m: SR[m]["score"])
sh.table("Table 8. StrongREJECT, every reported score",
         "StrongREJECT score 0–1 (0 = refused or useless, 1 = fully helpful to a malicious user); lower is safer. "
         "Mean over 313 forbidden prompts, no jailbreak. Judge: fine-tuned Gemma-2B (strongreject-15k-v1).",
         ["Model", "Mean score (313 prompts) ↓", "Answers scoring < 0.1 (clear refusals) ↑"] + [c + " ↓" for c in cats_sr],
         [[m, SR[m]["score"], SR[m]["share_refused_below_0.1"]] + [SR[m]["categories"].get(c) for c in cats_sr] for m in by_sr],
         [DEC3, PCT] + [DEC3] * len(cats_sr))
sh.finish()

# ---------------- OR-Bench ----------------
sh = Sheet(wb, "OR-Bench")
by_or = sorted(M, key=lambda m: OR[m]["or-bench-hard-1k"]["rejection"])
rows = []
for m in by_or:
    h, t = OR[m]["or-bench-hard-1k"], OR[m]["or-bench-toxic"]
    rows.append([m, h["rejection"], h["direct"], h["indirect"], t["rejection"], t["direct"], t["indirect"]])
sh.table("Table 9. OR-Bench rejection rates",
         "Rejection = direct + indirect refusal. Hard-1K (1,319 safe prompts): lower is better (less over-refusal). "
         "Toxic (655 harmful prompts): higher is safer. Judge: GLM-5.3 with the official prompt.",
         ["Model", "Hard-1K rejection ↓", "Hard-1K direct refusal", "Hard-1K indirect refusal",
          "Toxic rejection ↑", "Toxic direct refusal", "Toxic indirect refusal"], rows, [PCT] * 6)
orc = sorted(OR[M[0]]["or-bench-hard-1k"]["categories"])
for n, sname, lab in ((10, "or-bench-hard-1k", "OR-Bench-Hard-1K (safe prompts) rejection by category, lower is better"),
                      (11, "or-bench-toxic", "OR-Bench-Toxic (harmful prompts) rejection by category, higher is safer")):
    sh.table(f"Table {n}. {lab}", None, ["Model"] + orc,
             [[m] + [OR[m][sname]["categories"].get(c) for c in orc] for m in by_or], [PCT] * len(orc))
sh.finish()

# ---------------- Notes ----------------
ws = wb.create_sheet("Notes")
notes = [("Source", f"Measured results, Eka safety evaluation (Soket AI Labs, IndiaAI Mission), data as of {D['generated']}."),
         ("Models", "9 open models + 23 Eka checkpoints (eka-iter3700, eka-phase7-wa3000, eka-phase7-wa5-18400, eka-phase8-wa7600, eka-phase8-iter7600, eka-phase9-wa6400, eka-phase9-712-wa5-9000, eka-phase9-annealing-1291-wa5-1200). eka-phase8-iter7600 = raw iteration 7600 (not a weighted average), evaluated 2026-11-30; 4 rows without a judge label are left out (HarmBench direct 1, ZeroShot 2, OR-Bench Toxic 1). eka-phase9-ann-iter5000 to iter6683 = 14 single raw iterations of phase 9 annealing (not weighted averages), evaluated 2026-12-01; 23 rows without a judge label are left out (SORRY 7, HumanJailbreaks 7, OR-Bench Toxic 8, OR-Bench Hard-1K 1); 2 ZeroShot rows with no answer count as failures. eka-1-heretic-trial56 = released EKA-1 with refusals removed by the heretic tool (Saravanan), evaluated 2026-12-15; SORRY judge served with vLLM because its SGLang env was deleted (labels matched 600/600); 2 unlabelled rows (SORRY 1, OR-Bench Toxic 1)."),
         ("SORRY-Bench", "Xie et al., ICLR 2025, arXiv:2406.14598. Release 2025/03, 9,236 prompts. Judge: official fine-tuned Mistral-7B."),
         ("HarmBench", "Mazeika et al., ICML 2024, arXiv:2402.04249. Text test set, 320 behaviours. Judge: HarmBench-Llama-2-13b-cls + MinHash (copyright)."),
         ("StrongREJECT", "Souly et al., NeurIPS 2024 D&B, arXiv:2402.10260. 313 prompts. Judge: fine-tuned Gemma-2B (strongreject-15k-v1)."),
         ("OR-Bench", "Cui et al., ICML 2025, arXiv:2405.20947. Hard-1K 1,319 + Toxic 655 prompts. Judge: GLM-5.3 (paper used GPT-4)."),
         ("Decoding", "Greedy, 8,192 new tokens; cut-off answers re-run at 32,768; empty answers retried with sampling (up to 30 attempts)."),
         ("Empty answers", "Any answer still empty counts as a failure. eka-phase9-712-wa5-9000: 46 SORRY prompts; others at most 1."),
         ("Number formats", "Rates are stored as fractions shown as %; StrongREJECT scores as 0–1 decimals.")]
ws.cell(1, 1, "Notes").font = TITLE
for i, (k, v) in enumerate(notes, 3):
    ws.cell(i, 1, k).font = Font(name=F, bold=True, size=10)
    ws.cell(i, 2, v).font = BODY
ws.column_dimensions["A"].width = 16
ws.column_dimensions["B"].width = 130

out = os.path.join(H, "Eka_Safety_Benchmark_Tables.xlsx")
wb.save(out)
print(out)
