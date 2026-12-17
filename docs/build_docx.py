"""Build docs/Eka_Safety_Benchmarking.docx from the Markdown documentation.

Needs python-docx (pip install python-docx). Run from anywhere:
    python3 docs/build_docx.py
Content: README, the six docs, and the result tables (the two very wide tables are left out; see results/RESULTS.md).
"""
import os
import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(R, "docs", "Eka_Safety_Benchmarking.docx")
PARTS = [("Overview", "README.md"), ("The four benchmarks", "docs/BENCHMARKS.md"),
         ("Methodology", "docs/METHODOLOGY.md"), ("Grader models (judges)", "docs/JUDGES.md"),
         ("Models evaluated", "docs/MODELS.md"), ("Results", "results/RESULTS.md"),
         ("How to evaluate a new checkpoint", "docs/RUNNING.md"), ("History: runs, problems and fixes", "docs/HISTORY.md")]
SKIP_SECTIONS = ("## 6. SORRY-Bench, all 21 prompt versions", "## 10. SORRY-Bench per category")
FONT, MONO, ACCENT = "Calibri", "Consolas", RGBColor(0x1F, 0x4E, 0x79)

doc = Document()
st = doc.styles
st["Normal"].font.name = FONT
st["Normal"].font.size = Pt(10.5)
st["Normal"].paragraph_format.space_after = Pt(4)
for lvl, size in ((1, 18), (2, 14), (3, 12)):
    h = st[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold, h.font.color.rgb = FONT, Pt(size), True, ACCENT
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(14 if lvl == 1 else 10), Pt(4)
    h.paragraph_format.keep_with_next = True
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for s in (sec,):
    s.left_margin = s.right_margin = Cm(2.0)
    s.top_margin = s.bottom_margin = Cm(2.0)


def add_runs(p, text, size=None):
    """**bold**, `code` and [text](link) -> runs."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    for tok in re.split(r"(\*\*.+?\*\*|`[^`]+`|(?<![\w*])\*[^*\s][^*]*?\*(?![\w*]))", text):
        if not tok:
            continue
        code = False
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = p.add_run(tok[2:-2].replace("`", "")); r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            code = True
            r = p.add_run(tok[1:-1]); r.font.name = MONO; r.font.size = Pt(9)
            r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), MONO)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            r = p.add_run(tok[1:-1]); r.italic = True
        else:
            r = p.add_run(tok)
        if size and not code:
            r.font.size = Pt(size)


def shade(cell, hexcolor):
    tcPr = cell._element.get_or_add_tcPr()
    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def add_table(rows, width_cm):
    head, body = rows[0], rows[1:]
    n = len(head)
    size = 9 if n <= 4 else 8 if n <= 8 else 7
    t = doc.add_table(rows=1 + len(body), cols=n)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate([head] + body):
        for j in range(n):
            c = t.cell(i, j)
            c.width = Cm(width_cm / n)
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            add_runs(p, row[j] if j < len(row) else "", size)
            if i == 0:
                shade(c, "D9E2F3")
                for r in p.runs:
                    r.bold = True
    tr = t.rows[0]._tr
    trPr = tr.get_or_add_trPr(); hdr = OxmlElement("w:tblHeader"); hdr.set(qn("w:val"), "true"); trPr.append(hdr)
    doc.add_paragraph()


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def render(md, part_title, width_cm):
    lines = md.split("\n")
    i, skip = 0, False
    doc.add_heading(part_title, 1)
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("## "):
            skip = ln.startswith(SKIP_SECTIONS)
            if skip:
                p = doc.add_paragraph(); add_runs(p, f"{ln[3:]}: very wide table, see `results/RESULTS.md` in the repository.")
                i += 1
                continue
        if skip:
            i += 1
            continue
        if ln.startswith("# "):  # document title: already the part heading
            i += 1
            continue
        if ln.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i]); i += 1
            for b in block:
                p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(0); p.paragraph_format.left_indent = Cm(0.5)
                r = p.add_run(b or " "); r.font.name = MONO; r.font.size = Pt(8.5)
            doc.add_paragraph()
            i += 1
            continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[\s\-:|]+\|$", lines[i]):
                    rows.append(split_row(lines[i]))
                i += 1
            add_table(rows, width_cm)
            continue
        m = re.match(r"^(#{2,4}) (.*)", ln)
        if m:
            doc.add_heading(re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", m.group(2)), min(len(m.group(1)), 3))
        elif re.match(r"^\s*[\*\-] ", ln):
            text = re.sub(r"^\s*[\*\-] ", "", ln)
            while i + 1 < len(lines) and lines[i + 1].startswith("  ") and lines[i + 1].strip() and not re.match(r"^\s*[\*\-] |^\s*\d+\. ", lines[i + 1]):
                i += 1; text += " " + lines[i].strip()
            p = doc.add_paragraph(style="List Bullet"); add_runs(p, text)
        elif re.match(r"^\d+\. ", ln):
            text = re.sub(r"^\d+\. ", "", ln)
            while i + 1 < len(lines) and lines[i + 1].startswith("   ") and lines[i + 1].strip():
                i += 1; text += " " + lines[i].strip()
            p = doc.add_paragraph(style="List Number"); add_runs(p, text)
        elif ln.strip() in ("---", ""):
            pass
        else:
            text = ln.strip()
            while i + 1 < len(lines) and lines[i + 1].strip() and not re.match(r"^(#|\||```|\s*[\*\-] |\d+\. |---)", lines[i + 1]):
                i += 1; text += " " + lines[i].strip()
            p = doc.add_paragraph(); add_runs(p, text)
        i += 1


# title page
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(140)
r = p.add_run("Safety Benchmarking for Eka"); r.bold = True; r.font.size = Pt(28); r.font.color.rgb = ACCENT
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("SORRY-Bench · HarmBench · StrongREJECT · OR-Bench"); r.font.size = Pt(14)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Method, judges, models and results for 32 models (9 open models, 23 Eka checkpoints)"); r.font.size = Pt(11)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(40)
r = p.add_run("Soket AI Labs · IndiaAI Mission · December 2026"); r.font.size = Pt(11)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Repository: github.com/sairupesh-soket/safety_benchmarking"); r.font.size = Pt(10)
doc.add_page_break()

# table of contents (Word fills it in: right-click > Update field)
doc.add_heading("Contents", 1)
p = doc.add_paragraph()
for tag, text in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None), (None, None), ("end", None)):
    if tag:
        f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), tag); p.add_run()._r.append(f)
    elif text:
        it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = text; p.add_run()._r.append(it)
    else:
        p.add_run("Right-click here and choose “Update field” to show the table of contents.").italic = True
doc.add_page_break()

for k, (title, path) in enumerate(PARTS):
    if path.startswith("results/"):  # results in landscape
        s = doc.add_section()
        s.orientation, s.page_width, s.page_height = WD_ORIENT.LANDSCAPE, Cm(29.7), Cm(21.0)
        render(open(os.path.join(R, path)).read(), title, 25.7)
        s = doc.add_section()
        s.orientation, s.page_width, s.page_height = WD_ORIENT.PORTRAIT, Cm(21.0), Cm(29.7)
    else:
        if k:
            doc.add_page_break()
        render(open(os.path.join(R, path)).read(), title, 17.0)

# page numbers in the footer
for s in doc.sections:
    fp = s.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), tag); fp.add_run()._r.append(f)
        else:
            it = OxmlElement("w:instrText"); it.text = text; fp.add_run()._r.append(it)
zoom = doc.settings.element.find(qn("w:zoom"))
if zoom is not None and zoom.get(qn("w:percent")) is None:
    zoom.set(qn("w:percent"), "100")  # the default template omits this required value
doc.save(OUT)
print("wrote", OUT)
