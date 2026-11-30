#!/usr/bin/env python
"""Rebuild slide 4 (MODEL ARCHITECTURE) of the SENTINEL proposal deck:
three models — SigLIP + our from-scratch EfficientNet-B0 + wav2vec2 audio —
fused into one verdict. Native editable shapes (Canva-import friendly)."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor

SRC = r"C:\Users\Harshdeep Athawale\Downloads\SENTINEL - ML Project Proposal (UML501).pptx"
DST = r"C:\Users\Harshdeep Athawale\Downloads\SENTINEL - ML Project Proposal (UML501) - UPDATED.pptx"

BLACK = RGBColor(0x11, 0x11, 0x11)
GRAY  = RGBColor(0x55, 0x55, 0x55)
FILL  = RGBColor(0xF4, 0xF4, 0xF4)
ACC   = RGBColor(0x0B, 0x3D, 0x91)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation(SRC)
s4 = prs.slides[3]

# ---- 1. remove the old flattened diagram (keep title + subtitle text boxes) ----
removed = 0
for sh in list(s4.shapes):
    if sh.shape_type == 5:  # FREEFORM
        sh._element.getparent().remove(sh._element)
        removed += 1
print('removed old freeform shapes:', removed)

# ---- 2. subtitle ----
for sh in s4.shapes:
    if sh.has_text_frame and 'Face in.' in sh.text_frame.text:
        sh.text_frame.text = 'Face in. Three models. One verdict.'
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                r.font.bold = True
                r.font.color.rgb = BLACK

# ---- helpers ----
def box(x, y, w, h, fill=FILL, line=BLACK, lw=1.2):
    sp = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line; sp.line.width = Pt(lw)
    sp.shadow.inherit = False
    return sp

def set_text(sp, lines, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE):
    tf = sp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Pt(4)
    first = True
    for text, size, bold, color in lines:
        para = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        para.alignment = align
        run = para.add_run(); run.text = text
        run.font.size = Pt(size); run.font.bold = bold
        run.font.color.rgb = color; run.font.name = 'Arial'
        para.space_after = Pt(2)

def arrow(x, y, w, h, rot=0):
    sp = s4.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    sp.fill.solid(); sp.fill.fore_color.rgb = GRAY
    sp.line.fill.background(); sp.shadow.inherit = False
    if rot: sp.rotation = rot
    return sp

def line_conn(x1, y1, x2, y2):
    from pptx.enum.shapes import MSO_CONNECTOR
    ln = s4.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = GRAY; ln.line.width = Pt(1.5)
    return ln

# ---- 3. new diagram:  FACE -> [SigLIP | ours | wav2vec2] -> FUSION -> VERDICT ----
# input
face = box(10.15, 4.55, 1.55, 1.75, fill=WHITE, lw=1.5)
set_text(face, [('FACE CROP', 12, True, BLACK),
                ('224 x 224', 10, False, GRAY),
                ('+ audio', 9.5, False, GRAY)])

# three experts (stacked)
e1 = box(12.15, 1.55, 3.95, 2.05, fill=FILL)
set_text(e1, [('01 · SigLIP', 13.5, True, BLACK),
              ('Image Expert', 10.5, False, GRAY),
              ('Spots AI-manipulated faces', 10, False, GRAY),
              ('94.44% accuracy', 10.5, True, ACC)])

e2 = box(12.15, 4.0, 3.95, 2.45, fill=WHITE, lw=2.0)   # hero: ours
set_text(e2, [('02 · EfficientNet-B0', 13.5, True, BLACK),
              ('Ours — trained from scratch', 11, True, ACC),
              ('MBConv + SE · Linear(1280 -> 2)', 9.5, False, GRAY),
              ('99.79% test accuracy', 11, True, ACC)])

e3 = box(12.15, 6.85, 3.95, 2.05, fill=FILL)
set_text(e3, [('03 · wav2vec2', 13.5, True, BLACK),
              ('Audio Expert', 10.5, False, GRAY),
              ('Cloned & synthetic voices', 10, False, GRAY),
              ('92.86% accuracy', 10.5, True, ACC)])

# arrows: face -> each expert
arrow(11.75, 2.3, 0.35, 0.4)                    # to e1 (angled via connector look)
arrow(11.75, 5.15, 0.35, 0.4)                   # to e2
arrow(11.75, 7.6, 0.35, 0.4)                    # to e3

# fusion
fus = box(16.65, 4.55, 1.35, 1.75, fill=WHITE, lw=1.2)
set_text(fus, [('FUSION', 12, True, BLACK),
               ('weighted', 9.5, False, GRAY),
               ('blend', 9.5, False, GRAY)])

# arrows: each expert -> fusion
arrow(16.2, 2.3, 0.35, 0.4)
arrow(16.2, 5.15, 0.35, 0.4)
arrow(16.2, 7.6, 0.35, 0.4)

# verdict
ver = box(18.15, 4.25, 1.55, 2.35, fill=BLACK, line=None)
set_text(ver, [('VERDICT', 12, True, WHITE),
               ('DEEPFAKE / SUSPICIOUS / AUTHENTIC', 8.5, False, WHITE),
               ('+ confidence & evidence', 8.5, False, RGBColor(0xCC,0xCC,0xCC))])
arrow(18.05, 5.15, 0.35, 0.4)

# caption strip
cap = s4.shapes.add_textbox(Inches(10.15), Inches(9.35), Inches(9.4), Inches(0.75))
tf = cap.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.alignment = PP_ALIGN.LEFT
r = p.add_run()
r.text = ('Per frame:  blended = (1 - w)*SigLIP + w*ours   (w = 0.5)   |   '
          'audio fused at 0.6 video / 0.4 audio')
r.font.size = Pt(10.5); r.font.color.rgb = GRAY; r.font.name = 'Arial'
p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.LEFT
r2 = p2.add_run()
r2.text = 'Env-gated & failure-safe  |  ~27 ms/frame on CPU'
r2.font.size = Pt(10.5); r2.font.color.rgb = GRAY; r2.font.name = 'Arial'

prs.save(DST)
print('saved:', DST)
