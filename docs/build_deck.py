"""Build the DermAI presentation (.pptx) in the project's clinical-editorial style.

Master-quality, detailed deck: every number is the real measured result. Run with
`uv run python docs/build_deck.py`; outputs docs/DermAI_presentation.pptx.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIGS = HERE / "paper" / "figs"
SHOTS = HERE / "screenshots"

# clinical-editorial palette
PAPER = RGBColor(0xF6, 0xF5, 0xF1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1A, 0x1A, 0x17)
INK2 = RGBColor(0x5B, 0x56, 0x4E)
INK3 = RGBColor(0x94, 0x90, 0x8A)
EM = RGBColor(0x0F, 0x7D, 0x5F)
EM_SOFT = RGBColor(0xE7, 0xF1, 0xEC)
RED = RGBColor(0xBD, 0x3B, 0x30)
AMBER = RGBColor(0xB0, 0x6A, 0x1C)
VIOLET = RGBColor(0x6A, 0x4F, 0xB0)
LINE = RGBColor(0xDE, 0xDA, 0xD2)

SERIF = "Georgia"
SANS = "Helvetica Neue"
MONO = "Menlo"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = prs.slide_width, prs.slide_height


def slide(bg=PAPER):
    s = prs.slides.add_slide(BLANK)
    r = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    r.fill.solid(); r.fill.fore_color.rgb = bg
    r.line.fill.background()
    r.shadow.inherit = False
    return s


def box(s, x, y, w, h):
    return s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))


def text(tf, runs, size, color=INK, font=SANS, bold=False, align=PP_ALIGN.LEFT,
         space_after=6, line=1.15, italic=False, first=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_after = Pt(space_after)
    p.line_spacing = line
    if isinstance(runs, str):
        runs = [(runs, {})]
    for t, opt in runs:
        r = p.add_run(); r.text = t
        r.font.size = Pt(opt.get("size", size))
        r.font.name = opt.get("font", font)
        r.font.bold = opt.get("bold", bold)
        r.font.italic = opt.get("italic", italic)
        r.font.color.rgb = opt.get("color", color)
    return p


def rect(s, x, y, w, h, fill=None, line_color=None, line_w=0.75, rounded=False):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid(); shp.fill.fore_color.rgb = fill
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color; shp.line.width = Pt(line_w)
    shp.shadow.inherit = False
    return shp


def eyebrow(s, txt, x=0.9, y=0.62, color=EM):
    tf = box(s, x, y, 11, 0.4).text_frame
    tf.word_wrap = True
    text(tf, txt.upper(), 12.5, color=color, font=SANS, bold=True, first=True)


def heading(s, txt, x=0.9, y=1.0, w=11.5, size=32):
    tf = box(s, x, y, w, 1.3).text_frame
    tf.word_wrap = True
    text(tf, txt, size, color=INK, font=SERIF, first=True, line=1.05)


def footer(s, n):
    tf = box(s, 0.9, 7.02, 11.5, 0.35).text_frame
    p = text(tf, "DermAI · Skin Intelligence Lab", 9, color=INK3, first=True)
    tf2 = box(s, 11.6, 7.02, 1.6, 0.35).text_frame
    text(tf2, str(n), 9, color=INK3, align=PP_ALIGN.RIGHT, first=True)


def img(s, path, x, y, w=None, h=None, frame=True):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), **kw)
    if frame:
        rect(s, pic.left / 914400, pic.top / 914400, pic.width / 914400, pic.height / 914400,
             fill=None, line_color=LINE, line_w=1)
    return pic


def bullets(s, items, x, y, w, size=15, gap=10):
    tf = box(s, x, y, w, 5).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        if isinstance(it, tuple):
            lead, rest = it
            p = text(tf, [("▸  ", {"color": EM, "bold": True}), (lead, {"bold": True, "color": INK}),
                          (rest, {"color": INK2})], size, first=(i == 0), space_after=gap, line=1.2)
        else:
            text(tf, [("▸  ", {"color": EM, "bold": True}), (it, {"color": INK2})],
                 size, first=(i == 0), space_after=gap, line=1.2)


def bignum(s, x, y, num, label, color=EM, w=3.0, numsize=40):
    tf = box(s, x, y, w, 1.4).text_frame
    text(tf, num, numsize, color=color, font=SERIF, bold=True, first=True, space_after=2)
    text(tf, label.upper(), 10.5, color=INK3, font=SANS, bold=True, line=1.1)


# ── 1 · Title ──────────────────────────────────────────────────────────────
s = slide(WHITE)
rect(s, 0, 0, 13.333, 0.14, fill=EM)
box(s, 0.9, 2.1, 11.5, 0.4)
eyebrow(s, "Master's Research Project · Medical AI", y=2.05)
tf = box(s, 0.9, 2.55, 11.5, 2.2).text_frame
tf.word_wrap = True
text(tf, "Provenance Before Performance", 44, color=INK, font=SERIF, first=True, line=1.02)
text(tf, [("Forensic data analysis and a calibrated, retrieval-grounded ", {}),
          ("cascade", {"italic": True, "color": EM}), (" for skin-condition triage", {})],
     22, color=INK2, font=SERIF, line=1.1, space_after=0)
tf2 = box(s, 0.9, 5.4, 11.5, 1).text_frame
text(tf2, "A. K. M. Asifuzzaman", 16, color=INK, bold=True, first=True, space_after=2)
text(tf2, "DermAI — Skin Intelligence Lab   ·   github.com/A-K-M-Asifuzzaman/DERMAI", 12, color=INK3)
rect(s, 0, 7.36, 13.333, 0.14, fill=EM)

# ── 2 · The problem ────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Motivation")
heading(s, "Skin-image datasets teach models the wrong lesson")
bullets(s, [
    ("Shortcut learning.  ", "Deep nets match dermatologists on curated benchmarks, yet fail in the clinic — they solve a proxy correlated with the label but absent at deployment."),
    ("Dermatology is exposed.  ", "Public corpora are stitched from many sources — dermoscopic archives (HAM10000, ISIC) and clinical-photo scrapes — each with its own resolution, compression and artefacts (rulers, ink, watermarks)."),
    ("Merging is the trap.  ", "When datasets are combined, which dataset an image came from becomes predictive of the label. A model scores high without learning any pathology."),
], 0.9, 2.3, 11.6, size=16, gap=16)
rect(s, 0.9, 6.0, 11.5, 0.9, fill=EM_SOFT, rounded=True)
tf = box(s, 1.2, 6.12, 11, 0.7).text_frame
tf.word_wrap = True
text(tf, [("Thesis.  ", {"bold": True, "color": EM}),
          ("The primary deliverable is not an accuracy number — it is the evidence that the number measures pathology.", {"color": INK})],
     15, first=True, line=1.2)
footer(s, 2)

# ── 3 · Contributions ──────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Contributions")
heading(s, "Four contributions")
cards = [
    ("01", "Forensic protocol", "A group-aware leakage audit, a metadata-only provenance probe, and a pixel-level source probe for merged dermatology corpora.", EM),
    ("02", "Two-stage cascade", "An OOD gate that rejects non-skin, and a calibrated 21-class classifier that abstains — expressing 'not skin' and 'not sure'.", VIOLET),
    ("03", "Grounded advisor", "A multimodal LLM reconciles image, symptoms and the calibrated distribution against retrieved references; every claim is traceable.", AMBER),
    ("04", "Honest evaluation", "Leakage-free splits, bootstrap CIs, calibration, an ablation, and an estimated-skin-tone fairness analysis.", RED),
]
x0, y0, cw, ch, gap = 0.9, 2.35, 5.65, 1.95, 0.35
for i, (n, t, d, c) in enumerate(cards):
    cx = x0 + (i % 2) * (cw + gap)
    cy = y0 + (i // 2) * (ch + gap)
    rect(s, cx, cy, cw, ch, fill=WHITE, line_color=LINE, line_w=1, rounded=True)
    rect(s, cx, cy, 0.09, ch, fill=c)
    tf = box(s, cx + 0.35, cy + 0.2, cw - 0.6, ch - 0.35).text_frame
    tf.word_wrap = True
    text(tf, [(n + "   ", {"color": c, "bold": True, "size": 15, "font": MONO}), (t, {"color": INK, "bold": True, "size": 17, "font": SERIF})], 17, first=True, space_after=5)
    text(tf, d, 12.5, color=INK2, line=1.2)
footer(s, 3)

# ── 4 · Section divider: Forensics ─────────────────────────────────────────
def divider(txt, sub, n):
    s = slide(INK)
    rect(s, 0.9, 3.0, 0.7, 0.08, fill=EM)
    tf = box(s, 0.9, 3.2, 11.5, 1.5).text_frame
    tf.word_wrap = True
    text(tf, txt, 38, color=WHITE, font=SERIF, first=True, line=1.05)
    text(tf, sub, 16, color=RGBColor(0xB9, 0xC4, 0xBE))
    footer(s, n)
    return s
divider("Part I — Data forensics", "Measuring the shortcuts before trusting any model", 4)

# ── 5 · The corpus ─────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "The corpus")
heading(s, "108,264 images — and three defects")
row = [("54,000", "skin images"), ("27", "vendor folders"), ("54,264", "non-skin images"), ("0", "healthy-skin images")]
for i, (n, l) in enumerate(row):
    bignum(s, 0.9 + i * 3.05, 2.35, n, l, color=EM if i != 3 else RED)
bullets(s, [
    ("Defect 1 — augmentation leakage.  ", "Only 28,848 of 54,000 skin images are real; the rest are transforms padding each class to exactly 2,000."),
    ("Defect 2 — provenance shortcut.  ", "Each folder is one source dataset with a characteristic resolution; the source predicts the label."),
    ("Defect 3 — source confound in pixels.  ", "Watermarks and dermoscopy make the source recoverable even after canonicalisation."),
], 0.9, 3.8, 11.6, size=15, gap=13)
footer(s, 5)

# ── 6 · Leakage ────────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Defect 1 · Augmentation leakage")
heading(s, "The balance is manufactured")
bullets(s, [
    ("aug_1129_acne37  ⟵  acne37.  ", "Augmented files are transforms of a named base image. A random split scatters transforms across train and test — the model is scored on rotations it memorised."),
    ("Candidiasis: 275 real photos → 2,000 (7.3×).  ", "A random split there reports ~97% accuracy that means nothing."),
    ("The fix.  ", "Assign every file a group key = base-image identity; split on groups; drop all augmented copies from validation and test. The invariant is asserted in code and covered by tests."),
], 0.9, 2.35, 11.6, size=16, gap=16)
rect(s, 0.9, 5.9, 11.5, 0.95, fill=EM_SOFT, rounded=True)
tf = box(s, 1.2, 6.03, 11, 0.7).text_frame
text(tf, [("28,848", {"bold": True, "color": EM, "size": 18, "font": SERIF}),
          ("  real photographs of 54,000  —  the honest denominator for every split.", {"color": INK, "size": 15})], 15, first=True)
footer(s, 6)

# ── 7 · Provenance probe ───────────────────────────────────────────────────
s = slide()
eyebrow(s, "Defect 2 · Provenance shortcut")
heading(s, "99% skin-vs-non-skin — from file size alone")
img(s, FIGS / "provenance.png", 7.0, 1.9, w=5.6)
bullets(s, [
    "A random forest on image metadata only — width, height, aspect, file size — no pixels loaded.",
    ("Gate:  ", "99.0% (+36.4pp over the majority floor)."),
    ("Disease:  ", "39.6% on 27 classes; malignant & Melanoma are 100% identifiable with zero pixels."),
    ("Baseline matters.  ", "We measure against the majority-class floor, not uniform chance — the honest bar on imbalanced data."),
], 0.9, 2.15, 5.8, size=14.5, gap=12)
footer(s, 7)

# ── 8 · Canonicalisation payoff ────────────────────────────────────────────
s = slide()
eyebrow(s, "The fix, measured")
heading(s, "Canonicalisation kills the shortcut — accuracy survives")
# table
cols = ["Corpus", "Floor", "Metadata probe", "Trained CNN"]
rows = [
    ["Gate — raw", "62.6%", "99.0%", "~99% (worthless)"],
    ["Gate — canonical", "62.6%", "62.5%", "99.6%  ✓ earned"],
    ["Disease 27 — raw", "6.9%", "39.6%", "—"],
    ["Disease 20 — merged, canon.", "14.9%", "17.1%", "0.724"],
]
tx, ty, tw = 0.9, 2.35, 11.5
cwds = [4.3, 1.9, 2.9, 2.4]
rh = 0.62
# header
cx = tx
for j, c in enumerate(cols):
    rect(s, cx, ty, cwds[j], rh, fill=INK)
    tf = box(s, cx + 0.12, ty + 0.13, cwds[j] - 0.2, rh).text_frame
    text(tf, c, 12.5, color=WHITE, bold=True, first=True)
    cx += cwds[j]
for i, r in enumerate(rows):
    cx = tx
    bg = WHITE if i % 2 == 0 else RGBColor(0xFB, 0xFB, 0xF9)
    for j, cell in enumerate(r):
        rect(s, cx, ty + rh * (i + 1), cwds[j], rh, fill=bg, line_color=LINE, line_w=0.5)
        tf = box(s, cx + 0.12, ty + rh * (i + 1) + 0.12, cwds[j] - 0.2, rh).text_frame
        col = EM if ("99.6" in cell or "earned" in cell) else (RED if "worthless" in cell else INK2)
        text(tf, cell, 12, color=col, font=MONO if j > 0 else SANS, bold=("99.6" in cell), first=True)
        cx += cwds[j]
tf = box(s, 0.9, 5.7, 11.5, 1).text_frame
tf.word_wrap = True
text(tf, [("The payoff.  ", {"bold": True, "color": EM}),
          ("On raw data a decision tree on file size matched the gate. On canonical data the probe collapses to 58.5% balanced-acc while the CNN holds 99.6% — the retained signal is genuine, not provenance.", {"color": INK2})],
     14.5, first=True, line=1.25)
footer(s, 8)

# ── 9 · Source confound ────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Defect 3 · The deeper confound")
heading(s, "The source dataset is still recoverable — from pixels")
bignum(s, 0.9, 2.4, "93.4%", "source recovered from pixels", color=RED, numsize=46)
bignum(s, 4.3, 2.4, "62.4%", "majority floor", color=INK3, numsize=46)
bullets(s, [
    "DermNet clinical images carry a burned-in watermark; ISIC/HAM images are dermoscopic (uniform lighting, lesion fills frame).",
    "A CNN predicts the source at 93.4% after just two epochs — so Melanoma/BCC recall (0.97) is partly 'recognised the cancer dataset'.",
    ("Invisible to the metadata probe.  ", "It only reads dimensions and bytes — this cue lives in the pixels."),
], 0.9, 4.0, 11.6, size=15, gap=13)
rect(s, 0.9, 6.15, 11.5, 0.75, fill=RGBColor(0xFB, 0xEE, 0xEC), rounded=True)
tf = box(s, 1.2, 6.26, 11, 0.6).text_frame
text(tf, [("Open & documented.  ", {"bold": True, "color": RED}), ("A confound to state, not hide — next steps: watermark inpainting, domain-adversarial training.", {"color": INK})], 14, first=True)
footer(s, 9)

# ── 10 · Label fiction / curation ──────────────────────────────────────────
s = slide()
eyebrow(s, "Defect 4 · Label fiction — and curation")
heading(s, "We do not trust folder names")
bullets(s, [
    ("Two 'healthy skin' datasets, both bad.  ", "One was a beauty-marketing scrape (cosmetic poses, a product box); the other's 'Normal' folder was ~50% non-skin — a leopard, a banana, a barbecue grill."),
    ("Curate with an independent model.  ", "Zero-shot CLIP — no stake in the corpus — scores each image against 'a close-up photograph of human skin' vs decoys; survivors hand-inspected."),
    ("A useful accident.  ", "CLIP rejects portrait-framed photos. Correct: every disease image is a tight close-up, so portrait framing would itself become a shortcut."),
    ("Result.  ", "411 genuine healthy-skin images from two independent sources."),
], 0.9, 2.35, 11.6, size=15.5, gap=14)
footer(s, 10)

# ── 11 · Divider: System ───────────────────────────────────────────────────
divider("Part II — The system", "A calibrated, abstaining, retrieval-grounded cascade", 11)

# ── 12 · Architecture ──────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Architecture")
heading(s, "A cascade, not a black box")
img(s, FIGS / "architecture.png", 6.7, 1.75, w=6.0)
bullets(s, [
    ("Two exits.  ", "Reject (not skin) and abstain (not sure) — what a single classifier cannot express."),
    ("Two stages, not three.  ", "Healthy is the 21st class, not a separate binary — a third stage multiplies error (0.95³≈0.77) and its mistakes are unrecoverable."),
    ("The gate is load-bearing.  ", "A softmax over conditions would label a cat as eczema; the gate makes 'none of the above' possible."),
    ("The LLM communicates, not diagnoses.  ", "The CNN is the accountable, auditable number."),
], 0.9, 2.15, 5.7, size=13.5, gap=11)
footer(s, 12)

# ── 13 · Gate ──────────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Stage 1 · The OOD gate")
heading(s, "A model that scored 99.56% — and was broken")
bullets(s, [
    ("v1 was trained on pathology only.  ", "Its positive class had no healthy skin, so it scored genuine healthy forearms at median p(skin)=0.14 and rejected 96% of them — a live product bug the headline accuracy hid."),
    ("v2 fix.  ", "skin = diseased ∪ healthy, with a sub-group sampler (healthy is 1.4% of positives; balance on (label, is_healthy))."),
], 0.9, 2.35, 11.6, size=16, gap=15)
# before/after
data = [("v1", "0.9956", "14.6%", INK3), ("v2", "0.9899", "99.3%", EM)]
for i, (v, acc, heal, c) in enumerate(data):
    x = 0.9 + i * 5.9
    rect(s, x, 4.5, 5.55, 1.9, fill=WHITE, line_color=LINE, line_w=1, rounded=True)
    tf = box(s, x + 0.35, 4.65, 5, 1.7).text_frame
    text(tf, f"Gate {v}", 15, color=c, bold=True, first=True, space_after=6)
    text(tf, [(acc, {"bold": True, "size": 26, "font": SERIF, "color": INK}), ("  test balanced-acc", {"color": INK3, "size": 12})], 26, space_after=4)
    text(tf, [(heal, {"bold": True, "size": 22, "font": SERIF, "color": c}), ("  healthy-skin accepted", {"color": INK3, "size": 12})], 22)
tf = box(s, 0.9, 6.55, 11.5, 0.5).text_frame
text(tf, "v2's headline is lower and the product is strictly better — the higher number measured an easier, wrong task.", 13, color=INK2, italic=True, first=True)
footer(s, 13)

# ── 14 · Classifier + training ─────────────────────────────────────────────
s = slide()
eyebrow(s, "Stage 2 · The classifier")
heading(s, "21 classes, trained honestly")
img(s, FIGS / "training.png", 6.9, 2.2, w=5.8)
for i, (n, l, c) in enumerate([("0.724", "balanced accuracy", EM), ("0.922", "top-3 accuracy", VIOLET)]):
    bignum(s, 0.9 + i * 3.0, 2.2, n, l, color=c, numsize=38)
bullets(s, [
    "CI [0.706, 0.741] on the leakage-free test set.",
    ("Top-3 is the product metric.  ", "The UI shows a ranked differential of three."),
    ("Mild colour jitter.  ", "Hue carries diagnostic signal (erythema, pigmentation)."),
    ("Balanced sampling + balanced accuracy.  ", "~5× imbalance handled explicitly."),
], 0.9, 3.7, 5.8, size=13.5, gap=11)
footer(s, 14)

# ── 15 · Calibration ───────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Calibration")
heading(s, "Confidence you can act on")
img(s, FIGS / "reliability.png", 7.2, 2.0, w=5.4)
bignum(s, 0.9, 2.3, "0.040", "ECE · uncalibrated", color=RED)
bignum(s, 3.7, 2.3, "0.023", "ECE · T = 0.87", color=EM)
bullets(s, [
    "Temperature scaling on validation cuts ECE 42% — at zero accuracy cost (T cannot change the arg-max).",
    ("T < 1.  ", "The model was mildly under-confident — a side-effect of label smoothing that scaling corrects."),
    "Fitted temperature is written into the checkpoint, so serving is calibrated by default.",
], 0.9, 3.9, 5.9, size=14, gap=12)
footer(s, 15)

# ── 16 · Confusion ─────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Where the errors are")
heading(s, "Confusions a clinician also finds hard")
img(s, FIGS / "confusion.png", 0.9, 1.95, h=5.0)
bullets(s, [
    ("Fungal ↔ Eczema.  ", "The single largest off-diagonal (0.47)."),
    ("Sun Damage → Eczema, Lupus → Actinic Keratosis.  ", "Both clinically plausible."),
    ("Interpretation.  ", "Confusion concentrated on genuinely difficult pairs is evidence of learned dermatology, not noise."),
    ("Caveat.  ", "Melanoma & BCC lead at 0.97 — partly the source confound from Part I, not pure pathology."),
], 6.6, 2.2, 6.0, size=14, gap=14)
footer(s, 16)

# ── 17 · Fairness ──────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Fairness")
heading(s, "No detectable disparity across skin tone")
img(s, FIGS / "fairness.png", 6.9, 2.15, w=5.8)
bullets(s, [
    "No Fitzpatrick labels — tone estimated from pixels via the Individual Typology Angle (ITA).",
    ("1.6pp.  ", "Dark (0.704) vs very-light (0.720), with overlapping CIs — vs the 10–20pp drops commonly reported."),
    ("Why.  ", "The clinical-photo sources give 29% of the test set brown/dark representation."),
    ("Honest caveat.  ", "ITA measures the photograph, not constitutive tone; n=485 cannot rule out a smaller gap."),
], 0.9, 2.15, 5.8, size=13.5, gap=12)
footer(s, 17)

# ── 18 · RAG advisor ───────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Stage 3 · Grounded reasoning")
heading(s, "Four inputs meet — the LLM only communicates")
inputs = [("The image", "seen natively"), ("Symptom text", "duration, itch, spread — no photo has this"),
          ("Classifier top-k", "a calibrated distribution"), ("Retrieved passages", "MedlinePlus + Wikipedia")]
for i, (t, d) in enumerate(inputs):
    x = 0.9 + i * 2.95
    rect(s, x, 2.35, 2.8, 1.5, fill=WHITE, line_color=LINE, line_w=1, rounded=True)
    tf = box(s, x + 0.2, 2.5, 2.5, 1.3).text_frame
    tf.word_wrap = True
    text(tf, t, 14, color=EM, bold=True, first=True, space_after=4)
    text(tf, d, 11.5, color=INK2, line=1.15)
bullets(s, [
    ("Hybrid retrieval.  ", "BM25 (rare clinical tokens) + dense embeddings (paraphrase), fused by reciprocal rank fusion. 235 chunks, zero coverage gaps."),
    ("Grounding constraint.  ", "The model may assert nothing a retrieved passage doesn't support, and must report the classifier's uncertainty."),
    ("Why not ask an LLM directly?  ", "Then nothing is measurable — you cannot compute a confusion matrix or a calibration curve for prose."),
], 0.9, 4.25, 11.7, size=14.5, gap=13)
footer(s, 18)

# ── 19 · Explainability ────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Explainability — a caution")
heading(s, "Grad-CAM cannot detect the source confound")
tbl = [["Check", "Detects the confound?"],
       ["Metadata probe (dimensions, file size)", "No — blind after canonicalisation"],
       ["Grad-CAM (saliency)", "No — attention is on the lesion; modality is invisible"],
       ["Adversarial source probe", "Yes — 93.4% vs 62.4% floor"]]
tx, ty = 0.9, 2.4; cwds = [6.3, 5.2]; rh = 0.72
for i, r in enumerate(tbl):
    cx = tx
    for j, cell in enumerate(r):
        fill = INK if i == 0 else (EM_SOFT if i == 3 else WHITE)
        rect(s, cx, ty + i * rh, cwds[j], rh, fill=fill, line_color=LINE, line_w=0.5)
        tf = box(s, cx + 0.15, ty + i * rh + 0.15, cwds[j] - 0.25, rh).text_frame
        tf.word_wrap = True
        col = WHITE if i == 0 else (EM if i == 3 else INK2)
        text(tf, cell, 13, color=col, bold=(i == 0 or i == 3), first=True, line=1.1)
        cx += cwds[j]
tf = box(s, 0.9, 5.9, 11.5, 1).text_frame
tf.word_wrap = True
text(tf, [("The methodological point.  ", {"bold": True, "color": EM}),
          ("Two popular explainability checks both pass a model exploiting provenance. Only an adversarial provenance probe catches it — it should be standard practice for merged corpora.", {"color": INK2})],
     15, first=True, line=1.25)
footer(s, 19)

# ── 20 · The web system ────────────────────────────────────────────────────
s = slide(WHITE)
eyebrow(s, "The deployed system")
heading(s, "Live analyzer with per-prediction explainability")
if (SHOTS / "analyzer.png").exists():
    img(s, SHOTS / "analyzer.png", 0.9, 1.95, h=5.0)
bullets(s, [
    ("Where it looked.  ", "A Grad-CAM overlay beside the original — attention on the lesion, not the watermark."),
    ("Why it ranked.  ", "The full distribution with a calibrated confidence read."),
    ("What grounds it.  ", "Every clinical sentence traced to a MedlinePlus / Wikipedia passage, listed and linked."),
    ("Stack.  ", "FastAPI + React/Vite dashboard; predictions in ~1s, grounded guidance a few seconds after."),
], 6.7, 2.2, 6.0, size=13.5, gap=13)
footer(s, 20)

# ── 21 · Results summary ───────────────────────────────────────────────────
s = slide()
eyebrow(s, "Results at a glance")
heading(s, "What is honestly claimable")
metrics = [("0.9899", "OOD gate\nbalanced-acc", EM), ("0.922", "top-3\naccuracy", VIOLET),
           ("0.724", "top-1 balanced\n[0.706, 0.741]", EM), ("0.023", "calibration\nECE", AMBER),
           ("1.6pp", "skin-tone\nspread", EM), ("93.4%", "source confound\n(documented)", RED)]
for i, (n, l, c) in enumerate(metrics):
    x = 0.9 + (i % 3) * 3.95
    y = 2.4 + (i // 3) * 2.1
    rect(s, x, y, 3.7, 1.85, fill=WHITE, line_color=LINE, line_w=1, rounded=True)
    tf = box(s, x + 0.3, y + 0.28, 3.2, 1.4).text_frame
    text(tf, n, 34, color=c, font=SERIF, bold=True, first=True, space_after=4)
    for k, ln in enumerate(l.split("\n")):
        text(tf, ln.upper(), 11, color=INK3, bold=True, line=1.05, space_after=0)
footer(s, 21)

# ── 22 · Discussion ────────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Discussion")
heading(s, "Why this reports 0.72, not 0.95")
bullets(s, [
    ("Public 95%+ numbers come from four places:  ", "augmentation leakage; the provenance shortcut; plain accuracy on imbalanced data; or an easier task (binary, or 7 curated dermoscopic classes)."),
    ("Our 0.724 is a floor,  ", "established under conditions those numbers do not impose — grouped splits, no augmented test copies, the provenance shortcut removed."),
    ("Scaling confirms the ceiling.  ", "A 5× larger ConvNeXt-Small ties B0 (0.721 vs 0.724, CIs overlap) and calibrates worse — the bottleneck is label noise, not capacity."),
    ("The framing that wins the defence:  ", "not a high number, but the probe that proves the high numbers measure leakage."),
], 0.9, 2.35, 11.7, size=16, gap=15)
footer(s, 22)

# ── 23 · Limitations ───────────────────────────────────────────────────────
s = slide()
eyebrow(s, "Limitations")
heading(s, "Stated plainly")
bullets(s, [
    "A residual provenance signal survives canonicalisation (+2.2pp).",
    "The source confound is documented but not yet removed — inpainting and domain-adversarial training are next.",
    "The healthy class is small (411 images) and lighter-skin weighted.",
    "ITA strata are a coarse, illumination-sensitive proxy for skin tone.",
    "Labels are inherited from public scrapes — no clinical adjudication, no biopsy confirmation.",
    "An educational demonstrator, not a medical device.",
], 0.9, 2.35, 11.7, size=16, gap=13)
footer(s, 23)

# ── 24 · Conclusion ────────────────────────────────────────────────────────
s = slide(INK)
rect(s, 0.9, 1.7, 0.7, 0.08, fill=EM)
tf = box(s, 0.9, 1.9, 11.5, 1.3).text_frame
tf.word_wrap = True
text(tf, "Provenance before performance", 34, color=WHITE, font=SERIF, first=True, line=1.05)
bullets_dark = [
    "Measure the shortcuts a merged corpus offers — with cheap adversarial probes — before trusting any model.",
    "Report the probes beside the metrics: it converts an un-auditable accuracy into a defensible one.",
    "The result: a calibrated, abstaining, retrieval-grounded cascade, evaluated without leakage.",
]
tf = box(s, 0.9, 3.2, 11.5, 2.5).text_frame
tf.word_wrap = True
for i, b in enumerate(bullets_dark):
    text(tf, [("▸  ", {"color": EM, "bold": True}), (b, {"color": RGBColor(0xDC, 0xE8, 0xE2)})], 16, first=(i == 0), space_after=14, line=1.25)
tf2 = box(s, 0.9, 6.3, 11.5, 0.6).text_frame
text(tf2, "github.com/A-K-M-Asifuzzaman/DERMAI    ·    Not a medical device.", 13, color=INK3, first=True)
footer(s, 24)

out = HERE / "DermAI_presentation.pptx"
prs.save(str(out))
print(f"saved {out}  ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")
