"""Slide deck for the IER audit paper, in the style of Juan's 2026-12-03 progress-meeting template."""
import copy
import sys

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

import tempfile
from pathlib import Path

FIG = str(Path(__file__).resolve().parent) + "/"            # paper_figures/
TEMPLATE = "C:/Users/sorkw/OneDrive - McGill University/ppt_folder/2026-12-03-ProgressMeeting.pptx"
OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(FIG).parent / "IER_audit_paper_slides.pptx")
IMG = tempfile.mkdtemp(prefix="deck_img_") + "/"
CROPS = {"i_steps": ("fig2s2_interp_zoom", (30, 175, 1038, 1030)),   # panel (a) without its "(a)" header
         "e_steps": ("fig3s2_explain_zoom", (30, 175, 1038, 945)),
         "r_steps": ("fig4s2_reliab_zoom", (30, 175, 1038, 995)),
         "r_found": ("fig4s2_reliab_zoom", (1060, 92, 2100, 1275)),   # panel (b) without its header
         "families": ("fig_features", (0, 88, 2100, 836))}           # the five family cards, no top label row
for _k, (_n, _box) in CROPS.items():
    Image.open(FIG + _n + ".png").crop(_box).save(IMG + _k + ".png")

NAVY, TEAL, GREY, INK, ROW = "002060", "1F8A7E", "6B6F7A", "1A1A1A", "EEF2F8"
I_COL, E_COL, R_COL, FAIL, PANEL = "B9770E", "6C3483", "117A65", "B03A2E", "F4F6FA"
SECTIONS = ["Introduction", "Methods", "Results", "Discussion", "Conclusion"]

prs = Presentation(TEMPLATE)
tpl_slides = list(prs.slides)
slidenum_xml = copy.deepcopy(next(s for s in tpl_slides[1].shapes if s.name.startswith("Slide Number"))._element)


def rgb(h):
    return RGBColor.from_string(h)


def text(slide, x, y, w, h, paras, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         space_after=6, italic=False, margin=0.05, bullets=None):
    """paras: list of paragraphs; a paragraph is a string or a list of (text, overrides) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, Inches(margin))
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after)
        if bullets and bullets[i]:
            from pptx.oxml.ns import qn
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.28)))
            pPr.set("indent", str(-Inches(0.28)))
            if isinstance(bullets[i], str):
                clr = pPr.makeelement(qn("a:buClr"), {})
                clr.append(clr.makeelement(qn("a:srgbClr"), {"val": bullets[i]}))
                pPr.append(clr)
            pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "●" if isinstance(bullets[i], str) else "•"}))
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=None, line=None, line_w=2.25, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(line_w)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def badge(slide, x, y, d, letter, color, size=28):
    c = box(slide, x, y, d, d, fill=color, shape=MSO_SHAPE.OVAL)
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = letter
    r.font.size, r.font.bold, r.font.color.rgb = Pt(size), True, rgb("FFFFFF")
    return c


def arrow(slide, x, y, w=0.45, h=0.34, color=NAVY):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb(color)
    a.line.fill.background()
    a.shadow.inherit = False


def picture(slide, path, x, y, w=None, h=None):
    """Fit inside w x h (inches), keep the aspect ratio, centre in the box."""
    iw, ih = Image.open(path).size
    if w and h:
        s = min(w / iw, h / ih)
        pw, ph = iw * s, ih * s
        return slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    if w:
        return slide.shapes.add_picture(path, Inches(x), Inches(y), width=Inches(w))
    return slide.shapes.add_picture(path, Inches(x), Inches(y), height=Inches(h))


NOTES_SP = (
    '<p:sp xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/>'
    '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr>'
    '<p:spPr><a:xfrm><a:off x="685800" y="4400550"/><a:ext cx="5486400" cy="3600450"/></a:xfrm></p:spPr>'
    '<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>')


def set_notes(slide, notes):
    from lxml import etree
    ns = slide.notes_slide
    if ns.notes_text_frame is None:
        ns.shapes._spTree.append(etree.fromstring(NOTES_SP))
    ns.notes_text_frame.text = notes


def content_slide(title, section, notes, sources=None, backup=False):
    s = prs.slides.add_slide(prs.slide_layouts[2])
    ph = s.placeholders[104]
    ph.text_frame.text = ""
    r = ph.text_frame.paragraphs[0].add_run()
    r.text = title
    r.font.size, r.font.bold, r.font.color.rgb = Pt(28), True, rgb("FFFFFF")
    for k, name in enumerate(SECTIONS + (["Backup"] if backup else [])):
        cur = name == section
        text(s, 0.49 + 1.6 * k, 7.16, 1.46, 0.4, [name], size=16, bold=cur, color="FFFF00" if cur else "FFFFFF",
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    s.shapes._spTree.append(copy.deepcopy(slidenum_xml))
    if sources:
        text(s, 0.6, 6.42, 9.4, 0.32, [[("Sources: ", {"bold": True}), (sources, {})]], size=11, color=GREY,
             space_after=0)
    set_notes(s, notes)
    return s


def card(slide, x, y, w, h, head, lines, color, size=18, head_size=20, fill="FFFFFF", bullet=True, gap=8):
    box(slide, x, y, w, h, fill=fill, line=color)
    paras = [[(head, {"bold": True, "color": color, "size": head_size})]]
    flags = [False]
    for ln in lines:
        runs = [(ln, {})] if isinstance(ln, str) else ln
        flags.append(bullet and not runs[0][0].startswith(("▲", "▼")))
        paras.append(runs)
    text(slide, x + 0.2, y + 0.12, w - 0.4, h - 0.2, paras, size=size, space_after=gap, bullets=flags)


def compare(slide, x, y, w, rows, lw=1.75, size=14):
    """Study 1 vs Study 2 table: rows of (label, study 1, study 2, row height)."""
    cw = (w - lw) / 2
    for k, (head, col) in enumerate([("Study 1", GREY), ("Study 2", TEAL)]):
        box(slide, x + lw + k * cw + 0.03, y, cw - 0.06, 0.42, fill=col, shape=MSO_SHAPE.RECTANGLE)
        text(slide, x + lw + k * cw, y, cw, 0.42, [[(head, {"bold": True, "color": "FFFFFF"})]], size=17,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    yy = y + 0.47
    for k, (label, a, b, h) in enumerate(rows):
        if k % 2 == 0:
            box(slide, x, yy, w, h, fill=ROW, shape=MSO_SHAPE.RECTANGLE)
        text(slide, x + 0.08, yy, lw - 0.12, h, [[(label, {"bold": True, "color": NAVY})]], size=size,
             anchor=MSO_ANCHOR.MIDDLE, space_after=0)
        for j, v in enumerate((a, b)):
            text(slide, x + lw + j * cw + 0.06, yy, cw - 0.12, h, [v], size=size, anchor=MSO_ANCHOR.MIDDLE,
                 space_after=0)
        yy += h
    return yy


def checks_slide(title, notes, color, steps, passes, rows, sources=None):
    s = content_slide(title, "Methods", notes, sources)
    card(s, 0.6, 1.2, 5.6, 2.95, "How it works (both studies)", [[(f"{k + 1}.  ", {"bold": True, "color": color}),
                                                                  (t, {})] for k, t in enumerate(steps)],
         color, size=15, head_size=18, bullet=False, gap=6)
    card(s, 0.6, 4.3, 5.6, 2.0, "Passes if (both studies)", passes, color, size=15, head_size=18, fill=PANEL, gap=5)
    compare(s, 6.45, 1.2, 6.3, rows)
    return s


# ── title slide (template slide 1) ──────────────────────────────────────────────────────────────────────────────
t = tpl_slides[0]
for sh in t.shapes:
    if sh.is_placeholder and sh.placeholder_format.idx == 101:      # the big title ("Progress meeting" in the template)
        p = sh.text_frame.paragraphs[0]
        p.runs[0].text = "Towards Trustworthy Explanations of Whole-Slide Image Survival Models"
        p.runs[0].font.size = Pt(44)
        for r in p.runs[1:]:
            r.text = ""
    if sh.name == "deck subtitle":
        p = sh.text_frame.paragraphs[0]
        p.runs[0].text = "The IER Audit"
        for r in p.runs[1:]:
            r.text = ""
    if sh.name == "author block":
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if r.text.startswith("Date"):
                    r.text = "Date 2026/12/15"

# the old content slides (2 to 8) are dropped at the end, after the new slides exist (python-pptx names a new slide
# by the slide count, so dropping first would reuse a file name)
lst = prs.slides._sldIdLst
old_ids = list(lst)[1:8]
thanks = list(lst)[8]

# ── 2. why an audit ─────────────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Why we need an audit", "Introduction",
                  "Models are compared on one benchmark number. Then they come with explanations, and papers say they "
                  "could be used in the clinic. Those explanations are easily misread; nobody checks them.")
cols = [(0.6, "Judged on benchmarks", NAVY), (4.75, "They give explanations", NAVY),
        (8.9, "Papers claim clinical use", FAIL)]
for x, head, col in cols:
    box(s, x, 1.25, 3.85, 3.75, fill=PANEL, line="CDD4E2", line_w=1.25)
    text(s, x + 0.2, 1.4, 3.45, 0.5, [head], size=20, bold=True, color=col)
text(s, 0.8, 2.15, 3.45, 1.2, ["C-index"], size=48, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
text(s, 0.8, 3.45, 3.45, 1.4, ["One number: how well the model ranks patients by risk."], size=18,
     align=PP_ALIGN.CENTER)
for k, (q, col) in enumerate([("“This tissue drives the risk”", I_COL), ("“These features explain it”", E_COL),
                              ("“Trust it for these patients”", R_COL)]):
    b = box(s, 4.95, 2.05 + 0.92 * k, 3.45, 0.72, fill=col)
    text(s, 4.95, 2.05 + 0.92 * k, 3.45, 0.72, [q], size=18, bold=True, color="FFFFFF", align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE, space_after=0)
text(s, 9.1, 2.15, 3.45, 1.2, ["?"], size=60, bold=True, color=FAIL, align=PP_ALIGN.CENTER)
text(s, 9.1, 3.45, 3.45, 1.4, ["“The model could help clinicians.”", "But are its explanations true?"], size=18,
     align=PP_ALIGN.CENTER)
arrow(s, 4.47, 2.95)
arrow(s, 8.62, 2.95)
box(s, 0.6, 5.3, 12.15, 0.95, fill=NAVY)
text(s, 0.8, 5.3, 11.75, 0.95, ["Explanations are easily misread. The audit checks each one against the model "
                                "and against what happened to patients."], size=20, bold=True, color="FFFFFF",
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

# ── 3. the three checks ─────────────────────────────────────────────────────────────────────────────────────────
s = content_slide("The IER audit: three checks", "Introduction",
                  "Three checks, two questions each. Each question is decided by a pass rule.")
arms = [("I", "Interpretability", "Read the model's own weights", I_COL,
         ["Do the tissue weights match what the model uses?", "Does what it uses match outcome?"]),
        ("E", "Explainability", "Explain the score from outside", E_COL,
         ["Are named biomarkers linked to outcome?", "Do they explain the risk score?"]),
        ("R", "Reliability profiling", "Find who the model works for", R_COL,
         ["Can its errors be predicted?", "Does it rank some patient groups better or worse?"])]
for k, (letter, name, tag, col, qs) in enumerate(arms):
    x = 0.6 + 4.15 * k
    box(s, x, 1.25, 3.85, 4.95, fill=PANEL, line=col)
    badge(s, x + 0.25, 1.45, 0.95, letter, col, size=36)
    text(s, x + 1.35, 1.45, 2.4, 0.95, [[(name, {"bold": True, "color": col, "size": 22})]],
         anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text(s, x + 0.25, 2.55, 3.4, 0.6, [tag], size=18, italic=True, color=GREY)
    text(s, x + 0.25, 3.25, 3.4, 0.4, ["Asks"], size=16, bold=True, color=col)
    for j, q in enumerate(qs):
        badge(s, x + 0.25, 3.75 + 1.1 * j, 0.45, str(j + 1), col, size=16)
        text(s, x + 0.85, 3.68 + 1.1 * j, 2.85, 1.0, [q], size=18)

# ── 4. two studies ──────────────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Two studies", "Methods",
                  "Study 1 is the setting of many published papers: one cancer type, under 200 events. Study 2 pools "
                  "17 carcinoma types, about ten times the events.",
                  "TCGA diagnostic slides; progression-free interval from TCGA-CDR.")
box(s, 0.6, 1.25, 5.9, 4.5, fill="FFFFFF", line=GREY)
text(s, 0.85, 1.4, 5.4, 0.5, [[("Study 1: one cancer type at a time", {"bold": True, "color": GREY, "size": 22})]])
for j, (name, pts, ev) in enumerate([("Bladder", "379 patients", "163"), ("Breast", "1,060 patients", "139")]):
    y = 2.1 + 1.2 * j
    box(s, 0.85, y, 5.4, 1.0, fill=ROW)
    text(s, 1.0, y, 2.4, 1.0, [[(name, {"bold": True, "color": NAVY, "size": 22})], [(pts, {"size": 16})]],
         anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    text(s, 3.5, y, 2.6, 1.0, [[(ev, {"bold": True, "size": 36, "color": GREY}), ("  events", {"size": 18})]],
         align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
text(s, 0.85, 4.55, 5.4, 1.1, ["Under 200 events each: the size of many published papers that claim clinical use."],
     size=18)
box(s, 6.85, 1.25, 5.9, 4.5, fill="FFFFFF", line=TEAL)
text(s, 7.1, 1.4, 5.4, 0.5, [[("Study 2: 17 carcinoma types together", {"bold": True, "color": TEAL, "size": 22})]])
box(s, 7.1, 2.1, 5.4, 2.2, fill=ROW)
text(s, 7.25, 2.1, 5.1, 2.2, [[("6,937", {"bold": True, "size": 40, "color": TEAL}), ("  patients", {"size": 18})],
                              [("1,998", {"bold": True, "size": 40, "color": TEAL}), ("  events", {"size": 18})]],
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=4)
text(s, 7.1, 4.55, 5.4, 1.1, ["Patients are compared only within their own cancer type."], size=18)
text(s, 0.6, 5.85, 12.15, 0.5, [[("Same model design in both: ", {"bold": True, "color": NAVY}),
                                 ("one encoder and one learned weight per tissue type (8 or 9 in Study 1, 5 in "
                                  "Study 2).", {})]], size=18)

# ── 4b. how each study assigns tissue types ─────────────────────────────────────────────────────────────────────
s = content_slide("How each study assigns tissue types", "Methods",
                  "Every tile gets one tissue type. Study 1 used CONCH with one text prompt per tissue type, no "
                  "labelled tiles. Study 2 trained a small classifier on tiles labelled by pathologists, because "
                  "CONCH labelled only about half the tiles of a public colon set correctly.",
                  "Appendix, Tissue labels; maps from the Study 1 (bladder) and Study 2 (kidney) case-study patients.")
cols = [("Study 1: CONCH, no labelled tiles", GREY, "tissue_s1",
         ["CONCH, a model trained on images and their captions, compares each tile with one sentence per tissue "
          "type, “an H&E image of {tissue}”. The closest match wins.",
          "8 types in bladder, 9 in breast.",
          "Two pathologists rated sample tiles: bladder mostly correct, breast less so (tumour vs normal glands)."]),
        ("Study 2: a classifier trained on labelled tiles", TEAL, "tissue_s2",
         ["A small classifier reads each tile's UNI-2 embedding: tumour or not, then which other tissue. "
          "Trained on public tiles labelled by pathologists.",
          "5 types; tiles it cannot place go to “other”, not used by the model.",
          "On unseen hospitals: at least 97.4% of tumour tiles found in every type. Stroma just missed its mark "
          "(recall 0.843 vs 0.85)."])]
for k, (head, col, fig, lines) in enumerate(cols):
    x = 0.6 + 6.25 * k
    box(s, x, 1.2, 5.9, 4.6, fill="FFFFFF", line=col)
    text(s, x + 0.2, 1.27, 5.5, 0.45, [[(head, {"bold": True, "color": col, "size": 19})]], space_after=0)
    picture(s, FIG + "backup_figs/" + fig + ".png", x + 0.15, 1.75, w=5.6, h=2.15)
    text(s, x + 0.2, 3.92, 5.5, 1.88, [[(ln, {})] for ln in lines], size=14, space_after=3,
         bullets=[col] * len(lines))
box(s, 0.6, 5.9, 12.15, 0.48, fill=NAVY)
text(s, 0.8, 5.9, 11.75, 0.48, [[("Why Study 2 changed: ", {"bold": True, "color": "FFFF00"}),
                                 ("CONCH's prompts labelled only about half the tiles of a public colon set "
                                  "correctly.", {"color": "FFFFFF"})]], size=16, anchor=MSO_ANCHOR.MIDDLE,
     space_after=0, align=PP_ALIGN.CENTER)

# ── 5. interpretability ─────────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Interpretability", "Methods",
                  "A deep network cannot be read. A regression can. Our model sits in between: one weight per tissue "
                  "type that reads like a coefficient. Check I asks whether that reading is true.")
text(s, 0.6, 1.15, 12.15, 0.5, [[("Interpretable: ", {"bold": True, "color": I_COL}),
                                 ("the model's own parts can be read.", {})]], size=20)
picture(s, FIG + "fig_interp_spectrum.png", 0.6, 1.8, w=12.15, h=4.0)
text(s, 0.6, 5.85, 12.15, 0.5, [[("Check I tests whether the weights tell the truth.", {"bold": True,
                                                                                         "color": NAVY})]], size=20)

# ── 6. interpretability checks ──────────────────────────────────────────────────────────────────────────────────
checks_slide("Interpretability: the checks",
             "Same procedure and pass rules in both studies. What differs is the number of tissue types, how the "
             "held-out risk scores are made, and the stress tests.", I_COL,
             ["Hide tissue types in every combination. Each type is kept or hidden (2 choices), so the number of sets "
              "is 2 to the power of the number of types.",
              "Score each set by each patient's risk score (what the model uses) and by the C-index (link with "
              "outcome). Shapley values share the credit.",
              "Compare the weights with what the model uses, and what it uses with outcome."],
             ["Weights vs use: Spearman ρ > 0, permutation p < 0.05",
              "Use vs outcome: ρ > 0, patient-bootstrap 95% interval above 0"],
             [("Tissue types", "8 (bladder), 9 (breast)", "5", 0.5),
              ("Combinations", "2⁸ = 256, 2⁹ = 512", "2⁵ = 32", 0.5),
              ("Risk scores from", "models trained without the patient", "models trained without the patient's "
               "hospital", 0.8),
              ("C-index pairs", "within one cancer", "within the same cancer type", 0.55),
              ("Stress tests", "unseen hospitals (a separate run), planted signals, shuffled outcome, retraining on "
               "fewer tissue types", "planted signal in stroma; retraining on 150 to 1,200 events", 1.25)],
             "Appendix, check I methods for Study 1 and Study 2.")

# ── 7. explainability ───────────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Explainability", "Methods",
                  "Explain the score from outside, with features a pathologist can read. Tissue arrangement and "
                  "HoVer-Net cells are the two primary families.")
text(s, 0.6, 1.15, 12.15, 0.5, [[("Explainable: ", {"bold": True, "color": E_COL}),
                                 ("the risk score is explained with features a pathologist can read.", {})]],
     size=20)
picture(s, IMG + "families.png", 0.6, 1.8, w=12.15, h=4.0)
text(s, 0.6, 5.85, 12.15, 0.5, [[("Primary families: ", {"bold": True, "color": NAVY}),
                                 ("tissue arrangement and HoVer-Net cells. HistoPLUS and HistoAtlas are further "
                                  "families.", {})]], size=18)

# ── 8. explainability checks ────────────────────────────────────────────────────────────────────────────────────
checks_slide("Explainability: the checks",
             "Same two questions and rules. Study 1 first used texture features; it was then rerun with the "
             "biomarker families and rules of Study 2.", E_COL,
             ["Group features a pathologist can read into families, one per tool.",
              "Test each feature against outcome: a Cox model, then Benjamini-Hochberg within the family.",
              "A random forest learns the model's risk score from each family; compare with shuffled scores."],
             ["Linked: a feature with q < 0.025 (0.05 split over the 2 graded families)",
              "Explains: held-out R² above the 95th percentile of 20 shuffled risk scores"],
             [("First test", "texture (stain-intensity) features: none linked", "texture features: none linked",
               0.65),
              ("Graded families", "same as Study 2, run afterwards", "tissue arrangement (23), HoVer-Net cells (10)",
               0.65),
              ("Further families", "HistoPLUS (17), HistoAtlas (37)", "HistoPLUS (17), HistoAtlas (37)", 0.5),
              ("Patients", "376 bladder, 1,055 breast", "6,937", 0.45),
              ("Cox model", "one cancer", "stratified by cancer type", 0.45),
              ("Positive control", "HR 0.86 (bladder), 0.56 (breast)", "HR 0.90", 0.45)],
             "Appendix, check E methods; Study 1 with the biomarker families.")

# ── 9. reliability profiling ────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Reliability profiling", "Methods",
                  "Each patient gets an error. MED3pa learns rules that pick out groups of patients, and we look at "
                  "how well the model ranks patients inside each group.")
steps = [("1", "Error per patient", "Share of the patient's pairs the model ranks wrongly, within cancer type"),
         ("2", "MED3pa finds rules", "On clinical variables or biomarkers, for example cancer type"),
         ("3", "Patient profiles", "Groups where the model can be trusted more, or less")]
for k, (n, head, body) in enumerate(steps):
    x = 0.6 + 4.15 * k
    box(s, x, 1.3, 3.65, 3.6, fill=PANEL, line=R_COL)
    badge(s, x + 0.25, 1.5, 0.7, n, R_COL, size=24)
    text(s, x + 1.1, 1.5, 2.45, 0.7, [head], size=20, bold=True, color=R_COL, anchor=MSO_ANCHOR.MIDDLE,
         space_after=0)
    text(s, x + 0.25, 2.45, 3.2, 1.5, [body], size=18)
    if k < 2:
        arrow(s, x + 3.75, 2.9, color=R_COL)
for j in range(5):  # step 1 picture: dots, two coloured
    box(s, 0.95 + 0.55 * j, 4.1, 0.38, 0.38, fill=R_COL if j in (1, 3) else "B8BFCC", shape=MSO_SHAPE.OVAL)
chip = box(s, 5.0, 4.05, 2.9, 0.5, fill=R_COL)
text(s, 5.0, 4.05, 2.9, 0.5, ["cancer type = kidney"], size=16, bold=True, color="FFFFFF", align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.MIDDLE, space_after=0)
text(s, 9.15, 3.95, 3.2, 0.8, [[("▲ ", {"color": R_COL}), ("trusted more", {})],
                               [("▼ ", {"color": FAIL}), ("trusted less", {})]], size=16, space_after=2)
box(s, 0.6, 5.3, 12.15, 0.95, fill=NAVY)
text(s, 0.8, 5.3, 11.75, 0.95, ["Goal: know for which patients the risk score can be trusted."], size=20,
     bold=True, color="FFFFFF", align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)

# ── 10. reliability checks ──────────────────────────────────────────────────────────────────────────────────────
checks_slide("Reliability profiling: the checks",
             "Same questions and pass rules. Study 2 compares patients only within cancer type, adds image "
             "predictors, and adds a no-skill reference.", R_COL,
             ["Error per patient: the share of their pairs the model orders wrongly. High error: above the median, "
              "70th, 80th or 90th percentile.",
              "MED3pa learns which patients have high error and turns that into readable rules (groups).",
              "On held-out patients, compute the C-index inside each group."],
             ["Predictable: AUROC > 0.5, permutation p < 0.05/16",
              "Differs: a group in at least 5% of 200 runs whose C-index 95% interval excludes the all-patient "
              "value"],
             [("Error pairs", "within the cohort (one cancer)", "within the same cancer type", 0.55),
              ("Predictors", "clinical, or 30 stain-intensity features", "clinical, tissue arrangement, HistoAtlas",
               0.75),
              ("Settings", "4 cut-offs × 2 predictor sets × 2 cancers = 16", "4 cut-offs × 3 predictor sets = 12",
               0.75),
              ("60/40 split", "a new split per setting", "one split for all settings", 0.55),
              ("No-skill check", "not run", "20 shuffled risk scores per setting", 0.55)],
             "Appendix, check R methods for Study 1 and Study 2.")

# ── 11. results at a glance ─────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Results at a glance", "Results",
                  "Study 1 fails most checks, in both cancers. Study 2 passes all three.")
picture(s, FIG + "fig_glance.png", 0.6, 1.15, w=12.15, h=4.75)
box(s, 0.6, 5.95, 12.15, 0.55, fill=ROW)
text(s, 0.6, 5.95, 12.15, 0.55, [[("Study 1 fails most checks. ", {"bold": True, "color": FAIL}),
                                  ("Study 2 passes all three.", {"bold": True, "color": TEAL})]], size=20,
     align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, space_after=0)


def bar_chart(slide, x, y, w, h, cats, series, colors, vmin, vmax, fmt, labels=None, axis_title=None):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ch = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h),
                                cd).chart
    ch.font.size = Pt(16)
    ch.font.color.rgb = rgb(INK)
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.TOP
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(16)
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = vmin, vmax
    va.major_unit = 0.5 if vmax <= 1.0 else 10
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb("D9DCE3")
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(14)
    va.tick_labels.font.color.rgb = rgb(GREY)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = fmt, False
    if axis_title:
        va.has_title = True
        va.axis_title.text_frame.text = axis_title
        va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(14)
        va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
        va.axis_title.text_frame.paragraphs[0].runs[0].font.color.rgb = rgb(GREY)
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(16)
    ca.tick_labels.font.bold = True
    ca.format.line.color.rgb = rgb("9AA0AC")
    from pptx.enum.chart import XL_TICK_LABEL_POSITION
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 60, -10
    for k, ser in enumerate(plot.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = rgb(colors[k])
        ser.invert_if_negative = False
        for i in range(len(cats)):
            dl = ser.points[i].data_label
            dl.position = XL_LABEL_POSITION.OUTSIDE_END
            dl.font.size, dl.font.bold = Pt(16), True
            dl.font.color.rgb = rgb(INK)
            dl.has_text_frame = True
            dl.text_frame.text = labels[k][i] if labels else format(series[k][1][i], fmt.replace("0.00", ".2f"))
    return ch


# ── 12. interpretability results ────────────────────────────────────────────────────────────────────────────────
s = content_slide("Results: interpretability in both studies", "Results",
                  "The weights match what the model uses in all three cohorts. In breast cancer, what the model uses "
                  "does not match outcome. In Study 2, both questions pass.",
                  "Study 1 patient-bootstrap Shapley results; Study 2 shapley/check_i.json.")
bar_chart(s, 0.6, 1.15, 7.0, 5.15, ["Bladder", "Breast", "17 types"],
          [("Weights vs model use", (0.95, 0.73, 0.90)), ("Model use vs outcome", (0.88, -0.27, 0.70))],
          [I_COL, NAVY], -0.5, 1.0, "0.0",
          labels=[["0.95", "0.73", "0.90"], ["0.88", "−0.27", "0.70"]], axis_title="Spearman ρ")
card(s, 7.95, 1.25, 4.8, 3.6, "What it shows",
     ["Weights match what the model uses in all three.",
      [("Breast: ", {"bold": True, "color": FAIL}), ("the model leans on tissue that does not predict outcome.", {})],
      [("Study 2: ", {"bold": True, "color": TEAL}),
       ("tumour (40%) and stroma (27%) carry most of the score and most of the outcome signal.", {})]],
     I_COL, size=18)

# ── 13. explainability results ──────────────────────────────────────────────────────────────────────────────────
s = content_slide("Results: explainability in both studies", "Results",
                  "Share of features linked to outcome after correction, for the two primary families. Study 2: both "
                  "families. Study 1: none in bladder, only cell counts in breast.",
                  "results/pancan check_e_tissue, check_e_cell, check_e_study1 JSON files.")
bar_chart(s, 0.6, 1.15, 7.0, 5.15, ["Bladder", "Breast", "17 types"],
          [("Tissue arrangement", (0.0, 0.0, 43.5)), ("HoVer-Net cells", (0.0, 20.0, 50.0))],
          [E_COL, "B39BC8"], 0, 60, "0",
          labels=[["0/23", "0/23", "10/23"], ["0/10", "2/10", "5/10"]], axis_title="% of features linked (q < 0.025)")
card(s, 7.95, 1.25, 4.8, 5.05, "What it shows",
     [[("Study 2: ", {"bold": True, "color": TEAL}),
       ("both families linked; more immune cells in tumour, later progression (HR 0.90).", {})],
      [("Study 1: ", {"bold": True, "color": FAIL}), ("none in bladder; only immune cells in breast.", {})],
      "In both, the biomarkers explain the risk score (held-out R² 0.22 to 0.33).",
      "Texture features: none linked in either study."],
     E_COL, size=18)

# ── 14. reliability results ─────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Results: reliability profiling in both studies", "Results",
                  "Study 1: bladder fails both questions, breast partly passes. Study 2: errors beat a model with no "
                  "skill in 10 of 12 settings, and we find profiles where the model can be trusted more or less.",
                  "Study 1 MED3pa results; Study 2 check_r_{clinical,tissue,histoatlas}.json.")
text(s, 0.6, 1.15, 4.0, 0.45, [[("Study 1", {"bold": True, "color": GREY, "size": 22})]])
for j, (name, a, b, ca, cb) in enumerate([("Bladder", "Errors predictable: no test passes", "Groups that differ: 0 of 34",
                                           FAIL, FAIL),
                                          ("Breast", "Errors predictable: AUROC 0.67", "Groups that differ: 3 of 125",
                                           TEAL, I_COL)]):
    y = 1.7 + 2.35 * j
    box(s, 0.6, y, 4.0, 2.1, fill=ROW)
    text(s, 0.8, y + 0.12, 3.6, 1.9, [[(name, {"bold": True, "color": NAVY, "size": 22})], a, b],
         size=18, space_after=8, bullets=[False, ca, cb])
text(s, 4.95, 1.15, 3.9, 0.45, [[("Study 2", {"bold": True, "color": TEAL, "size": 22})]])
picture(s, IMG + "r_found.png", 4.85, 1.6, w=4.45, h=4.75)
card(s, 9.5, 1.65, 3.25, 4.65, "What it shows",
     ["Errors beat no skill in 10 of 12 settings.", "Groups differ in 7 of 12.",
      [("▲ ", {"color": R_COL}), ("Trusted more: kidney clear-cell and papillary", {})],
      [("▼ ", {"color": FAIL}), ("Trusted less: stroma rarely next to tumour", {})]], R_COL, size=17, bullet=True)

# ── 15. sample size ─────────────────────────────────────────────────────────────────────────────────────────────
s = content_slide("Why sample size matters", "Discussion",
                  "Retraining on fewer events, check I needs about 600 events to pass reliably. Study 1's cohorts have "
                  "139 and 163. So Study 2's biomarker results count for more than Study 1's.",
                  "events curve, 3 repeats per size (paper_figures/fig_events).")
picture(s, FIG + "fig_events.png", 0.6, 1.15, w=12.15, h=3.2)
pts = [("About 600 events", "Check I needs about 600 events; Study 1 had 139 and 163."),
       ("Small cohorts miss things", "Under 200 events, a real link to outcome can go undetected."),
       ("Study 2 counts for more", "Its biomarker links hold after correction, on 1,998 events.")]
for k, (head, body) in enumerate(pts):
    x = 0.6 + 4.15 * k
    box(s, x, 4.55, 3.85, 1.75, fill=ROW)
    text(s, x + 0.2, 4.65, 3.45, 1.6, [[(head, {"bold": True, "color": NAVY, "size": 20})], [(body, {})]], size=17,
         space_after=6)

# ── 16. a step towards trustworthy ──────────────────────────────────────────────────────────────────────────────
s = content_slide("A step towards trustworthy", "Conclusion",
                  "The audit is not a proof. It is a tool to prepare models for the clinic: it says what to fix. No "
                  "audit makes a model perfect; each check passed is a step towards trustworthy.")
rows = [("1", "A tool, not a proof", "It guides how to prepare a model for the clinic: enough events, biomarkers "
                                     "a pathologist can read, and known weak spots.", NAVY),
        ("2", "What it showed", "Trained like many published models (Study 1), the model fails most checks. With 17 "
                                "cancer types (Study 2), it passes all three.", TEAL),
        ("3", "Why do it", "No model is perfect. Each check a model passes is a step towards trustworthy.", I_COL)]
for k, (n, head, body, col) in enumerate(rows):
    y = 1.3 + 1.55 * k
    box(s, 0.6, y, 12.15, 1.35, fill=ROW)
    badge(s, 0.85, y + 0.3, 0.75, n, col, size=24)
    text(s, 1.85, y + 0.08, 10.7, 1.25, [[(head, {"bold": True, "color": col, "size": 22})], [(body, {})]], size=18,
         space_after=4, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 5.95, 12.15, 0.45, [[("Next: ", {"bold": True, "color": NAVY}),
                                  ("the audit as a Python tool, so others can run it on their own models.", {})]],
     size=18)

# ── backup slides (hidden; shown only when jumped to during questions) ────────────────────────────────────────
# Each one sits right after the main slide it explains and carries that slide's section in the bottom bar.
n_main = len(prs.slides) - 9          # 1 title + 7 old template slides + 1 thank-you are not new main slides
BACKUP_AFTER = {   # backup title -> main slide it follows
    "Backup: the model": "How each study assigns tissue types",
    "Backup: outcome and C-index": "Two studies",
    "Backup: Shapley values (check I)": "Interpretability: the checks",
    "Backup: Spearman ρ and the exact permutation test": "Interpretability: the checks",
    "Backup: the patient bootstrap": "Interpretability: the checks",
    "Backup: stress tests for check I": "Interpretability: the checks",
    "Backup: Cox models and Benjamini-Hochberg (check E)": "Explainability: the checks",
    "Backup: feature families and the positive control": "Explainability: the checks",
    "Backup: does a family explain the risk score?": "Explainability: the checks",
    "Backup: patient error (check R)": "Reliability profiling: the checks",
    "Backup: MED3pa": "Reliability profiling: the checks",
    "Backup: AUROC, Bonferroni and the group C-index": "Reliability profiling: the checks",
    "Backup: the no-skill reference": "Reliability profiling: the checks",
    "Backup: how a row is graded": "Results at a glance",
}
SECTION_OF = {"Two studies": "Methods", "How each study assigns tissue types": "Methods", "Interpretability: the checks": "Methods",
              "Explainability: the checks": "Methods", "Reliability profiling: the checks": "Methods",
              "Results at a glance": "Results"}


BK = FIG + "backup_figs/"


FIGCAP = {"bk_model": "Figure: one Study 2 patient (kidney cancer)", "bk_cindex": "Figure: toy example",
          "bk_shapley": "Figure: Study 2", "bk_spearman": "Figure: Study 2",
          "bk_bootstrap": "Figure: Study 2 (left); both studies (right)", "bk_stress": "Figure: Study 2",
          "bk_bh": "Figure: Study 2, HoVer-Net features", "bk_families": "Figure: Study 2",
          "bk_explains": "Figure: Study 1 (bladder, breast) and Study 2", "bk_error": "Figure: toy patient; cut-offs "
          "from Study 2", "bk_med3pa": "Figure: Study 2, clinical predictors", "bk_groupc": "Figure: Study 2",
          "bk_noskill": "Figure: Study 2", "bk_grade": "Figure: Study 2, check R"}


def backup(title, color, plain, example, audit, fig, notes, sources=None, toy=False, figcap=""):
    """A hidden slide that teaches one method: plain words, a worked example, a figure, and the audit, by study.

    audit = (both studies, Study 1, Study 2)."""
    b = content_slide(title, SECTION_OF[BACKUP_AFTER[title]], notes, sources)
    card(b, 0.6, 1.15, 5.9, 2.8, "In plain words", plain, color, size=15, head_size=17, gap=5)
    card(b, 0.6, 4.05, 5.9, 2.3, "Example" + (" (toy numbers)" if toy else ": our data"), example, color, size=15,
         head_size=17, fill=PANEL, gap=5)
    picture(b, BK + fig + ".png", 6.7, 1.1, w=6.05, h=3.45)
    figcap = figcap or FIGCAP.get(fig, "")
    if figcap:
        text(b, 6.7, 4.52, 6.05, 0.3, [figcap], size=12, italic=True, color=GREY, align=PP_ALIGN.RIGHT, space_after=0)
    both, s1, s2 = audit
    box(b, 6.7, 4.85, 6.05, 1.5, fill="FFFFFF", line=NAVY, line_w=1.5)
    text(b, 6.82, 4.88, 5.85, 0.45, [[("In the audit" + (": " if both else ""), {"bold": True, "color": NAVY}),
                                      (both, {})]], size=14, anchor=MSO_ANCHOR.MIDDLE, space_after=0)
    for k, (head, col, body) in enumerate([("Study 1", GREY, s1), ("Study 2", TEAL, s2)]):
        text(b, 6.82 + 2.95 * k, 5.33, 2.85, 1.0, [[(head + "  ", {"bold": True, "color": col}), (body, {})]],
             size=13, space_after=0)
    b._element.set("show", "0")
    return b


backup("Backup: the model", NAVY,
       ["The model reads a slide and gives a risk score. A higher score means a higher risk of progression.",
        "It cuts the slide into small tiles, and a tissue map names the tissue in each tile.",
        "It summarises each tissue type, then adds the summaries with one learned weight per type."],
       ["A patient from Study 2 with kidney clear-cell cancer, stage IV.",
        "Tumour gets 31% of the weight, stroma 23%, the other three types 13 to 17%.",
        "Risk score at the 97th percentile: higher than 97% of patients. The cancer progressed at 48 days."],
       ("one learned weight per tissue type.",
        "8 or 9 tissue types. Risk scores from models trained without the patient (about 100 rounds).",
        "5 tissue types. Risk scores from models trained without the patient's hospital (20 rounds)."),
       "bk_model",
       "Walk through one patient: slide, tissue map, one weight per tissue type, risk score.",
       "Study 2 case study (paper_figures/fig_case_study2); weights from the Study 2 Shapley table.")
backup("Backup: outcome and C-index", NAVY,
       ["Outcome: the time until the cancer progresses or comes back, or the patient dies with it "
        "(progression-free interval, TCGA-CDR).",
        "Some patients leave the study before anything happens. We only know they were fine until then.",
        "The C-index takes every pair where we know who progressed first. Did that patient get the higher risk? "
        "0.5 is a coin flip, 1 is perfect."],
       ["A progressed first and has the highest risk, so A–B, A–C and A–D are right.",
        "B progressed before D, but B's risk is lower: wrong.",
        "C left at 2 years, so B–C and C–D can't be judged. 3 right out of 4: C-index 0.75."],
       ("the outcome is progression-free interval in both studies.",
        "One cancer per model; pairs from the whole cohort.",
        "Pairs only within the same cancer type. C-index 0.625 overall, 0.53 to 0.77 by type."),
       "bk_cindex",
       "Four made-up patients show what a pair is, which pairs count, and how the C-index is counted.",
       "Study 2 C-index per type: results/pancan/appendix_study2_numbers.json.", toy=True)
backup("Backup: Shapley values (check I)", I_COL,
       ["How much does each tissue type bring? Hide some types and see how the result changes.",
        "Hiding one type matters more or less depending on which others are hidden, so we try every "
        "combination.",
        "A type's Shapley value is its average gain over all of them. Each type is kept or hidden, so 5 types "
        "give 2 × 2 × 2 × 2 × 2 = 32 combinations: few enough to try all, so it is exact."],
       ["C-index 0.50 with no tissue, 0.58 with tumour alone, 0.57 with stroma alone, 0.62 with both.",
        "Tumour adds 8 points on its own and 5 after stroma. Its Shapley value is the average, 6.5 points.",
        "Stroma: (7 + 4) / 2 = 5.5 points. The two add up to the full gain, 12 points."],
       ("hiding a type sets its summary to zero.",
        "8 or 9 types: 2⁸ = 256 or 2⁹ = 512 combinations.",
        "5 types: 2⁵ = 32 combinations."),
       "bk_shapley",
       "Shapley values share the credit fairly between tissue types. Toy example with two types, then the real "
       "Study 2 values.",
       "Study 2 Shapley table (appendix, Table tab:shapley17).", toy=True)
backup("Backup: Spearman ρ and the exact permutation test", I_COL,
       ["Spearman ρ compares two rankings: +1 is the same order, 0 unrelated, −1 reversed.",
        "We rank the 5 tissue types by weight and by how much the model uses them. If the weights tell the "
        "truth, the two orders match.",
        "Could the match be luck? Only 120 orderings of 5 types exist, so we check them all. The share that "
        "match at least as well is the p-value."],
       ["Study 2: the two rankings differ by one swap, normal epithelium and immune. ρ = 0.90.",
        "Of the 120 orderings, 5 reach 0.90 or more: the same order, or one swap of neighbours.",
        "p = 5/120 = 0.042, below 0.05: pass."],
       ("weights vs model use passes if ρ > 0 and p < 0.05.",
        "8 or 9 types. Bladder ρ = 0.95 (p = 0.001), breast 0.73 (p = 0.031): both pass.",
        "5 types, 120 orderings: only ρ ≥ 0.90 can pass. ρ = 0.90, p = 0.042."),
       "bk_spearman",
       "Only 5 tissue types, so the test is exact: we list all 120 orderings.",
       "Study 2 Shapley table; results/pancan/reference_study2.json.")
backup("Backup: the patient bootstrap", I_COL,
       ["Second question of check I: do the tissue types the model uses most also predict outcome best?",
        "We redraw the patients at random, with replacement (some twice, some not at all), and recompute ρ. "
        "1,000 times.",
        "The middle 95% of those values is the interval. It shows how much ρ moves with other patients."],
       ["Study 2: fat ranks fifth by model use but third by outcome, so ρ = 0.70. Interval 0.50 to 1.00, all "
        "above 0: pass.",
        "Bladder (Study 1): ρ = 0.88, interval 0.12 to 0.95: pass.",
        "Breast (Study 1): ρ = −0.27, interval −0.67 to 0.48: fail."],
       ("passes if ρ > 0 and the whole 95% interval is above 0.",
        "Pairs within one cancer. Bladder passes, breast fails.",
        "Pairs only within the same cancer type. ρ = 0.70: passes."),
       "bk_bootstrap",
       "The bootstrap shows how much the ranking would move with other patients.",
       "reference_study2.json; results/patient_bootstrap_shapley_{blca,brca}.json.")
backup("Backup: stress tests for check I", I_COL,
       ["Planted signal: we make a fake outcome that depends on one tissue type and train the model on it. We "
        "know the right answer, so we can grade check I.",
        "Unseen hospitals: does check I give the same answer on hospitals the model never saw?",
        "Events curve: we retrain on fewer events to see how many check I needs."],
       ["Study 2, planted in stroma: stroma took 38.1% of the weight, the other four 15.2 to 15.6%.",
        "Use vs outcome passed (ρ 0.70): stroma comes first in both. Weights vs use failed (ρ 0.30): four "
        "almost equal weights have no real order.",
        "Events: both pass in 2 of 3 repeats from 600 events."],
       ("check I needs about 600 events (2 of 3 repeats pass).",
        "Unseen hospitals (a separate run), planted signals, shuffled outcome. 163 and 139 events.",
        "Every score from unseen hospitals, signal planted in stroma, events curve (150 to 1,200)."),
       "bk_stress",
       "The stress tests show when check I can be trusted, and that it needs about 600 events.",
       "Appendix Table tab:planted17; results/pancan/curve_summary.csv.")
backup("Backup: Cox models and Benjamini-Hochberg (check E)", E_COL,
       ["A Cox model asks whether patients with more of a feature progress earlier or later. It gives a "
        "hazard ratio (HR) per standard deviation.",
        "HR 1 means no link. HR 0.90 means 10% lower risk of progression, for each standard deviation more.",
        "Many tests find some links by luck. Benjamini-Hochberg raises the bar for each test; the p-value "
        "after this correction is called q."],
       ["Study 2, the 10 HoVer-Net features. Sort their p-values. Each gets a bar: (its rank / 10) × 0.025.",
        "The 5th is the last below its bar, so the first 5 are linked (q < 0.025).",
        "Immune cells in tumour: HR 0.90. More immune cells, later progression."],
       ("linked if q < 0.025 (α 0.05 over 2 graded families).",
        "One cancer per Cox model. Texture features first: none linked. Then rerun with Study 2's families.",
        "Cox model stratified by cancer type: each type keeps its own baseline risk."),
       "bk_bh",
       "Every feature is tested on its own, then corrected for the number of tests in its family.",
       "results/pancan/check_e_cell_prognostic_hovernet_all.json.")
backup("Backup: feature families and the positive control", E_COL,
       ["Features come in families, one per tool. Two are graded: tissue arrangement (23 features from our "
        "tissue map) and HoVer-Net cells (10; HoVer-Net finds and labels each cell).",
        "Two more are reported with the same rules: HistoPLUS cells (17) and HistoAtlas (37), two other "
        "cell tools.",
        "Positive control: a result fixed in advance that a working test must find."],
       ["Tissue arrangement: how much of each tissue, how often stroma lies next to tumour.",
        "The control: more immune cells in tumour should mean later progression.",
        "HR 0.90, 0.87 and 0.87 with the three cell tools. All below 1, as expected."],
       ("the same families and control in both studies.",
        "376 bladder, 1,055 breast patients. Tissue 0 of 23 in both; HoVer-Net 0 and 2 of 10. Control HR 0.86, "
        "0.56.",
        "Tissue 10 of 23 (5,885 patients, without the 1,052 explored); HoVer-Net 5 of 10. Control HR 0.90."),
       "bk_families",
       "The positive control shows the test can find a known biology signal.",
       "results/pancan/reference_study2.json (check_e).")
backup("Backup: does a family explain the risk score?", E_COL,
       ["Second question of check E: do the features explain the model's risk score? (Not the outcome.)",
        "A random forest (500 decision trees that vote) learns the risk score from a family's features on "
        "70% of the patients. We test it on the other 30%.",
        "R² is the share of the risk score's variation it gets right: 0 is nothing, 1 is everything."],
       ["Study 2, HoVer-Net + tissue arrangement: R² 0.29. On shuffled risk scores the same fit gets about 0 "
        "(95th percentile −0.01): pass.",
        "Bladder and breast cancer (Study 1): R² 0.22 to 0.33, all pass.",
        "So 22% to 33% of the risk score's variation is explained by features a pathologist can read."],
       ("R² must beat the 95th percentile of 20 shuffled fits.",
        "Bladder and breast, 3 families each: R² 0.22 to 0.33. All 6 pass.",
        "Scores shuffled within cancer type. R² 0.26 to 0.29. All 3 pass."),
       "bk_explains",
       "About a quarter of the risk score is explained by features a pathologist can read.",
       "reference_study2.json; results/pancan/check_e_study1_explains.json.")
backup("Backup: patient error (check R)", R_COL,
       ["The C-index scores all patients at once. To ask for whom the model is wrong, each patient needs an "
        "error.",
        "Take every pair the patient is in that can be judged. The error is the share the model orders wrongly "
        "(equal risks count half).",
        "A patient is “high error” if the error is above a cut-off."],
       ["P progressed at 2 years, with risk 0.7.",
        "A, C and E: right. B progressed earlier but got a lower risk: wrong. D was still fine after P "
        "progressed but got a higher risk: wrong.",
        "Wrong in 2 of 5 pairs: error 0.40. The median error in Study 2 is 0.32, so P is “high error” at "
        "that cut-off."],
       ("high error: above the median, 70th, 80th or 90th pct.",
        "Pairs from the whole cohort (one cancer).",
        "Pairs only within the same cancer type. A patient with no pair counts as low error."),
       "bk_error",
       "Patient error turns the C-index into one number per patient.",
       "Cut-offs: results/pancan/appendix_study2_numbers.json (clinical).", toy=True)
backup("Backup: MED3pa", R_COL,
       ["MED3pa looks for groups of patients where the model is more, or less, reliable.",
        "A first model learns which patients our model gets wrong, from clinical variables or biomarkers. "
        "Then a small decision tree splits the patients on those variables.",
        "Each path down the tree is a rule anyone can read, a profile."],
       ["Rules are learned on 60% of the patients and checked on the other 40%.",
        "Study 2, clinical variables, 70th-percentile cut-off: “cancer type = kidney clear-cell”.",
        "197 of the evaluation patients, C-index 0.735 against 0.634 for all. Found in 95% of 200 runs."],
       ("200 runs; groups in ≥ 5% of runs kept; 60/40 split.",
        "Predictors: clinical, or 30 stain-intensity features. A new split for each setting.",
        "Predictors: clinical, tissue arrangement, HistoAtlas. One split for all settings."),
       "bk_med3pa",
       "MED3pa gives readable rules for where the model works better or worse.",
       "results/pancan/appendix_study2_numbers.json (check R, clinical).")
backup("Backup: AUROC, Bonferroni and the group C-index", R_COL,
       ["Errors predictable? AUROC is the chance that a high-error patient gets a higher predicted error than a "
        "low-error one. 0.5 is chance.",
        "p-value: shuffle the labels 2,000 times. Study 1 had 16 tests, so each needs p < 0.05/16 = 0.003 "
        "(Bonferroni). Study 2 uses the same bar.",
        "Group differs? Resample its patients 1,000 times for a 95% interval of its C-index."],
       ["Clinical variables, median cut-off: AUROC 0.61, p = 0.0005. Predictable.",
        "Kidney clear-cell: 0.735 (0.66 to 0.80). All patients score 0.634, outside the interval: better.",
        "Stroma rarely next to tumour: 0.538 (0.46 to 0.62), against 0.637: worse."],
       ("differs: interval excludes the all-patient C-index.",
        "16 tests: 4 cut-offs × 2 predictor sets × 2 cancers, so p < 0.05/16.",
        "12 settings, same bar kept. Predictable in 12 of 12, groups differ in 7 of 12."),
       "bk_groupc",
       "Bonferroni keeps the strictness of Study 1. The group interval says whether a group really differs.",
       "results/pancan/appendix_study2_numbers.json (check R).")
backup("Backup: the no-skill reference", R_COL,
       ["A trap: a model with no skill can still have errors that look predictable.",
        "A patient's error depends on how many pairs the patient has, which follows cancer type and follow-up "
        "time. Clinical variables can predict that, whatever the risk scores.",
        "So we rerun the check on risk scores shuffled within cancer type: a model with no skill."],
       ["An early test run: a model with C-index 0.504, no skill, still reached AUROC 0.74.",
        "Study 2: all 12 settings pass the rule, and in 10 the AUROC is also above the no-skill 95th "
        "percentile.",
        "Not with clinical variables at the 80th and 90th percentile cut-offs."],
       ("reported beside the grade; it never changes the grade.",
        "Not run.",
        "20 shuffles within cancer type per setting; 3 also go through MED3pa."),
       "bk_noskill",
       "Why we compare with shuffled scores: error is partly predictable even without skill.",
       "reference_study2.json; dry run in docs/PANCAN_AUDIT_NOTES.md.")
backup("Backup: how a row is graded", NAVY,
       ["Each question has a pass rule, written before any result was seen and never changed.",
        "Some questions are asked in several settings. Check R in Study 2 has 4 cut-offs × 3 sets of "
        "predictors = 12.",
        "A row of the results table (one question, one study) passes if every setting passes, partly if some "
        "do, and fails if none do."],
       ["Errors predictable: 12 of 12 settings pass, so Pass.",
        "Groups differ: 7 of 12, so Partly.",
        "Study 1, bladder: no setting passes either question, so Fail."],
       ("the same rules in both studies, fixed before any result.",
        "Check R: 4 cut-offs × 2 predictor sets in each cancer.",
        "Check R: 4 cut-offs × 3 predictor sets = 12. The ier_audit tool reproduces every grade."),
       "bk_grade",
       "Same rules for both studies; nothing tuned after seeing results.",
       "results/pancan/reference_study2.json (grades).")

set_notes(tpl_slides[0], "Today: the IER audit paper. Why we need an audit, the three checks, the two studies, "
                         "what we found, and why it is a step towards trustworthy models.")
set_notes(tpl_slides[8], "Questions and feedback.")
for sid in old_ids:
    prs.part.drop_rel(sid.rId)
    lst.remove(sid)
# thank-you slide after the main slides, before the hidden backup slides
lst.remove(thanks)
lst.insert(1 + n_main, thanks)


def slide_title(sid):
    ph = [p for p in prs.part.related_part(sid.rId).slide.placeholders if p.placeholder_format.idx == 104]
    return ph[0].text_frame.text if ph else ""


# move each hidden backup slide right after the main slide it explains, keeping their order
last = {}
for sid in [x for x in lst if slide_title(x) in BACKUP_AFTER]:
    main = BACKUP_AFTER[slide_title(sid)]
    anchor = last[main] if main in last else next(x for x in lst if slide_title(x) == main)
    lst.remove(sid)
    anchor.addnext(sid)
    last[main] = sid
# drop the template's PowerPoint sections (Cover, IER audit, WITNESS, ...); they do not fit this deck
for ext in list(prs.part._element.iter("{http://schemas.openxmlformats.org/presentationml/2006/main}ext")):
    if ext.find("{http://schemas.microsoft.com/office/powerpoint/2010/main}sectionLst") is not None:
        ext.getparent().remove(ext)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
