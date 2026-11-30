#!/usr/bin/env python
"""Render SENTINEL_PROJECT_REPORT.md to PDF matching the professor's sample
(Project Report sample (1).pdf) exactly:

- US Letter, 1-inch margins
- Times New Roman throughout, all black (no colors)
- Title page: Times-Bold 20pt subject; 'Project Report' BoldItalic 14;
  'submitted...'/'for the award of degree of'/'Submitted By' Italic 14;
  degree Bold 16; names Bold 14; dept/institute/place Times 14; date Times 15 — all centered
- 'Abstract' heading: Times-Bold 20 centered; abstract body: Times 12 justified (no indent)
- Section headings: 'N. Title' Times-Bold 20, 18pt left indent, each section on a new page
- Section body: Times 12 justified, 36pt left indent, no first-line indent
- Figure captions: 'Figure N:Caption' Times-Bold 10, centered
"""
import os, re
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                Table, TableStyle, PageBreak, HRFlowable)
from reportlab.lib.utils import ImageReader

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD = os.path.join(ROOT, 'SENTINEL_PROJECT_REPORT.md')
PDF = os.path.join(ROOT, 'SENTINEL_PROJECT_REPORT.pdf')
PDF_DL = os.path.join(os.path.expanduser('~'), 'Downloads', 'SENTINEL_PROJECT_REPORT.pdf')

PAGE_W, PAGE_H = LETTER
# Platypus frames add 6pt internal padding; subtract it so text edge = exactly 1 inch like the sample
MARGIN = 1 * inch - 6
CONTENT_W = PAGE_W - 2 * MARGIN
BLACK = colors.black

def st(name, **kw):
    base = dict(fontName='Times-Roman', fontSize=12, leading=16,
                alignment=TA_JUSTIFY, textColor=BLACK, spaceAfter=8)
    base.update(kw)
    return ParagraphStyle(name, **base)

S = {
    # title page
    'subject':  st('subject', fontName='Times-Bold', fontSize=20, leading=26, alignment=TA_CENTER, spaceAfter=0),
    'projrep':  st('projrep', fontName='Times-BoldItalic', fontSize=14, leading=20, alignment=TA_CENTER, spaceAfter=0),
    'ital14':   st('ital14', fontName='Times-Italic', fontSize=14, leading=20, alignment=TA_CENTER, spaceAfter=0),
    'degree':   st('degree', fontName='Times-Bold', fontSize=16, leading=22, alignment=TA_CENTER, spaceAfter=0),
    'name14':   st('name14', fontName='Times-Bold', fontSize=14, leading=20, alignment=TA_CENTER, spaceAfter=0),
    'plain14':  st('plain14', fontSize=14, leading=20, alignment=TA_CENTER, spaceAfter=0),
    'date15':   st('date15', fontSize=15, leading=21, alignment=TA_CENTER, spaceAfter=0),
    # content
    'hcenter':  st('hcenter', fontName='Times-Bold', fontSize=20, leading=26, alignment=TA_CENTER, spaceAfter=14),
    'h1':       st('h1', fontName='Times-Bold', fontSize=20, leading=26, alignment=TA_LEFT, leftIndent=18, spaceBefore=0, spaceAfter=12),
    'h2':       st('h2', fontName='Times-Bold', fontSize=14, leading=19, alignment=TA_LEFT, leftIndent=36, spaceBefore=8, spaceAfter=6),
    'body':     st('body', leftIndent=36),
    'abstract': st('abstract'),
    'caption':  st('caption', fontName='Times-Bold', fontSize=10, leading=13, alignment=TA_CENTER, spaceBefore=3, spaceAfter=10),
    'code':     st('code', fontName='Courier', fontSize=8.5, leading=10.5, alignment=TA_LEFT, leftIndent=36, spaceAfter=8),
    'bullet':   st('bullet', leftIndent=48, bulletIndent=30, spaceAfter=4),
}

def esc(t):
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def inline(t):
    t = esc(t)
    t = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', t)
    t = re.sub(r'\*([^*\n]+)\*', r'<i>\1</i>', t)
    t = re.sub(r'`([^`]+)`', r'<font face="Courier">\1</font>', t)
    return t

def norm_heading(h):
    # '1.Introduction' -> '1. Introduction' (sample style)
    m = re.match(r'^(\d+)\.\s*(.+)$', h.strip())
    if m:
        return f'{m.group(1)}. {m.group(2)}'
    return h

def norm_caption(t):
    return re.sub(r'(Figure \d+):\s+', r'\1', t)

IMG_RE = re.compile(r'!\[[^\]]*\]\(([^)]+)\)')

def add_image(path, max_w):
    if not os.path.exists(path):
        return Paragraph(f'<i>[missing image: {esc(path)}]</i>', S['caption'])
    iw, ih = ImageReader(path).getSize()
    w = max_w
    h = w * ih / iw
    if h > 6.2 * inch:
        h = 6.2 * inch
        w = h * iw / ih
    return Image(path, width=w, height=h, hAlign='CENTER')

def parse_table(lines):
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip('|').split('|')]
        rows.append(cells)
    if len(rows) > 1 and all(re.fullmatch(r':?-{2,}:?', c or '-') for c in rows[1]):
        rows = [rows[0]] + rows[2:]
    data = [[Paragraph(inline(c), st('cell', fontSize=11, leading=14)) for c in r] for r in rows]
    for c in data[0]:
        c.style = ParagraphStyle('hdr', parent=st('hdr'), fontName='Times-Bold', fontSize=11, leading=14)
    t = Table(data, colWidths=[CONTENT_W / len(rows[0])] * len(rows[0]), hAlign='CENTER')
    t.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 0.5, BLACK),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,0), (-1,-1), 3), ('BOTTOMPADDING', (0,0), (-1,-1), 3),
    ]))
    return t

def render():
    with open(MD, encoding='utf-8') as f:
        lines = f.read().split('\n')
    story = []
    i = 0
    in_code = False; code_buf = []
    in_table = False; table_buf = []
    title_done = False
    body_style = S['body']

    def flush_code():
        nonlocal code_buf
        if code_buf:
            story.append(Paragraph(esc('\n'.join(code_buf)).replace('\n', '<br/>'), S['code']))
            code_buf = []
    def flush_table():
        nonlocal table_buf
        if table_buf:
            story.append(parse_table(table_buf)); story.append(Spacer(1, 8)); table_buf = []

    while i < len(lines):
        raw = lines[i].rstrip('\n')
        if raw.strip().startswith('```'):
            if in_code: flush_code(); in_code = False
            else: flush_table(); in_code = True
            i += 1; continue
        if in_code:
            code_buf.append(raw); i += 1; continue
        if raw.strip().startswith('|'):
            flush_code(); in_table = True; table_buf.append(raw); i += 1; continue
        if in_table:
            flush_table(); in_table = False
        s = raw.strip()
        if not s:
            i += 1; continue

        # ---- title page ----
        if not title_done and not s.startswith('## '):
            block = []
            j = i
            while j < len(lines) and not lines[j].strip().startswith('## '):
                block.append(lines[j].strip()); j += 1
            block = [b for b in block if b]
            if block:
                story.append(Spacer(1, 1.3 * inch))
                story.append(Paragraph(inline(block[0].lstrip('#').strip()), S['subject']))
                story.append(Spacer(1, 1.5 * inch))
                rest = block[1:]
                k = 0
                while k < len(rest):
                    b = rest[k]
                    if b.lower() == 'project report':
                        story.append(Paragraph(inline(b), S['projrep'])); story.append(Spacer(1, 8))
                    elif b.startswith('submitted in partial'):
                        story.append(Paragraph(inline(b), S['ital14'])); story.append(Spacer(1, 4))
                    elif b.startswith('for the award'):
                        story.append(Paragraph(inline(b), S['ital14'])); story.append(Spacer(1, 12))
                    elif b == 'Bachelor of Technology':
                        story.append(Paragraph(inline(b), S['degree'])); story.append(Spacer(1, 12))
                    elif b == 'Submitted By':
                        story.append(Paragraph(inline(b), S['ital14'])); story.append(Spacer(1, 8))
                    elif re.match(r'^[A-Z][a-zA-Z ]+\(\d+\)$', b):  # names with roll
                        story.append(Paragraph(inline(b), S['name14'])); story.append(Spacer(1, 6))
                    elif b.startswith('November 20') or b.startswith('May,'):
                        story.append(Spacer(1, 10)); story.append(Paragraph(inline(b), S['date15']))
                    elif b.startswith('Department'):
                        story.append(Spacer(1, 14)); story.append(Paragraph(inline(b), S['plain14']))
                    else:
                        story.append(Paragraph(inline(b), S['plain14'])); story.append(Spacer(1, 6))
                    k += 1
                story.append(PageBreak())
                title_done = True
                i = j
                continue
            title_done = True

        if s == '---':
            i += 1; continue  # sample has no horizontal rules

        if s.startswith('## '):
            flush_code()
            h = norm_heading(s[3:])
            if h.strip().lower() == 'abstract':
                story.append(Paragraph('Abstract', S['hcenter']))
                body_style = S['abstract']
            else:
                story.append(PageBreak())
                story.append(Paragraph(inline(h), S['h1']))
                body_style = S['body']
            i += 1; continue
        if s.startswith('### '):
            story.append(Paragraph(inline(norm_heading(s[4:])), S['h2'])); i += 1; continue

        imgs = IMG_RE.findall(s)
        if imgs and IMG_RE.sub('', s).strip() == '':
            story.append(Spacer(1, 6))
            paths = [p.strip() for p in imgs]
            if len(paths) == 1:
                story.append(add_image(os.path.join(ROOT, paths[0]), CONTENT_W - 40))
            else:
                cells = [add_image(os.path.join(ROOT, p), (CONTENT_W - 40) / len(paths) - 8) for p in paths]
                tt = Table([cells], colWidths=[(CONTENT_W - 40) / len(paths)] * len(paths))
                tt.setStyle(TableStyle([('VALIGN', (0,0), (-1,-1), 'MIDDLE'), ('ALIGN', (0,0), (-1,-1), 'CENTER')]))
                story.append(tt)
            story.append(Spacer(1, 2))
            i += 1; continue

        if re.match(r'\*\*Figure \d+', s):
            story.append(Paragraph(inline(norm_caption(s)), S['caption'])); i += 1; continue

        if re.match(r'^\d+\.\s', s):
            story.append(Paragraph(inline(s), S['bullet'], bulletText='•')); i += 1; continue
        if s.startswith('- '):
            story.append(Paragraph(inline(s[2:]), S['bullet'], bulletText='•')); i += 1; continue

        para = [s]; i += 1
        while i < len(lines):
            nx = lines[i].rstrip('\n').strip()
            if (not nx or nx.startswith('#') or nx.startswith('|') or nx.startswith('```')
                    or nx.startswith('- ') or re.match(r'^\d+\.\s', nx)
                    or re.match(r'\*\*Figure \d+', nx) or IMG_RE.findall(nx)):
                break
            para.append(nx); i += 1
        story.append(Paragraph(inline(' '.join(para)), body_style))

    flush_code(); flush_table()
    doc = SimpleDocTemplate(PDF, pagesize=LETTER,
                            leftMargin=MARGIN, rightMargin=MARGIN,
                            topMargin=MARGIN, bottomMargin=MARGIN,
                            title='SENTINEL - Deepfake Detection & Authenticity Verification System',
                            author='Harshdeep Athawale, Girikshit')
    doc.build(story)
    import shutil
    shutil.copyfile(PDF, PDF_DL)
    print('PDF written:', PDF, os.path.getsize(PDF), 'bytes')
    print('Copied to :', PDF_DL)

if __name__ == '__main__':
    render()
