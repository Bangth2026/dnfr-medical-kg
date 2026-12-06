import copy, re, sys
from docx import Document
from docx.shared import Pt
MS, SUP, OUT = sys.argv[1:4]
ms = Document(MS); sup = Document(SUP)
TITLE_OLD = "Which parts of a neuro-fuzzy path reasoner should be learned? A controlled component analysis on medical knowledge graphs"
TITLE_NEW = ("Should a Neuro-Fuzzy Reasoner Learn Its T-Norm? Identifiability of Parametric T-Norms in "
             "Differentiable Path Reasoning on Medical Knowledge Graphs")
MAP = [("Sections 4.2--4.4", "Sections V-B to V-D"), ("Sections 4.2–4.4", "Sections V-B to V-D"),
       ("Section 3.1", "Section III-A"), ("Section 3.2", "Section III-B"), ("Section 3.3", "Section III-D"),
       ("Section 3.4", "Sections IV-B and IV-C"), ("Section 3.5", "Section IV-A"), ("Section 3.6", "Section IV-D"),
       ("Section 4.1", "Section V-A"), ("Section 4.2", "Section V-B"), ("Section 4.3", "Section V-C"),
       ("Section 4.4", "Section V-D"), ("Section 4.5", "Section V-E"), ("Section 4.6", "Section V-F"),
       ("Section 5.3", "Section VI-C"), ("Section 7", "the Acknowledgment and Data and Code Availability sections"),
       ("Table 1", "Table II"), ("Table 2", "Table III"), ("Table 3", "Table IV"), ("Table 4", "Table V"),
       ("Table 5", "Table S25 (Table VI of the main text in short form)"), ("Table 6", "Table S26 (Table VII of the main text in short form)"),
       ("Figure 1", "Fig. 1"), ("Figure 2", "Fig. 2")]
def fix_text(t):
    t = t.replace(TITLE_OLD, TITLE_NEW)
    for a, b in MAP:
        t = re.sub(re.escape(a).replace("\\ ", "[ \\u00a0]") + r"(?!\.?\d)", b, t)
    return t
def fix_par(p):
    full = p.text; new = fix_text(full)
    if new == full: return 0
    # try run-local first
    done = True
    for r in p.runs:
        r.text = fix_text(r.text)
    if p.text != new:   # match spanned runs: put all text in first run
        rs = p.runs; rs[0].text = new
        for r in rs[1:]: r.text = ""
    return 1
from docx.oxml.ns import qn
n = 0
for pel in sup.element.body.iter(qn('w:p')):
    ts = list(pel.iter(qn('w:t')))
    if not ts: continue
    full = "".join(t.text or "" for t in ts); new = fix_text(full)
    if new == full: continue
    n += 1
    for t in ts: t.text = fix_text(t.text or "")
    if "".join(t.text or "" for t in ts) != new:
        ts[0].text = new
        for t in ts[1:]: t.text = ""
print("paragraphs changed", n)
# note after title
first = sup.paragraphs[0]
note = sup.paragraphs[1].insert_paragraph_before(
    "Supplementary material for the IEEE Transactions on Fuzzy Systems submission. Section, table and figure numbers "
    "of the main text follow the IEEE style of the manuscript (for example, Section V-D, Table III, Fig. 2). Sections "
    "S1–S8 report every result behind the main text; Section S9 gives the full versions of three tables that the main "
    "text shows in shortened form. Every number is generated from the released result files "
    "(https://github.com/Bangth2026/dnfr-medical-kg; Zenodo concept DOI 10.5281/zenodo.23879352).")
for r in note.runs: r.italic = True
# S9 before References heading
ref_h = [p for p in sup.paragraphs if p.text.strip() == "References"][0]
h = ref_h.insert_paragraph_before("S9. Full versions of tables shortened in the main text", style=ref_h.style)
def caption_text(idx):
    return ms.paragraphs[idx].text
items = [(95, 4, "Table S25", "Table 5"), (100, 5, "Table S26", "Table 6"), (74, 1, "Table S27", "Table 2")]
for pidx, tidx, new, old in items:
    cap = caption_text(pidx).replace(old + ".", new + ".", 1)
    cap = fix_text(cap)
    cp = ref_h.insert_paragraph_before("")
    parts = cap.split(".", 1)
    r1 = cp.add_run(parts[0] + "."); r1.bold = True
    cp.add_run(parts[1])
    tbl = copy.deepcopy(ms.tables[tidx]._tbl)
    ref_h._p.addprevious(tbl)
    ref_h.insert_paragraph_before("")
sup.save(OUT); print("saved", OUT)
