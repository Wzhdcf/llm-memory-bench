"""把方案 markdown 转成中文排版规范的 docx（支持标题 / 列表 / 加粗 / 表格）。"""
import re, sys
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn

FONT = '微软雅黑'
DARK = RGBColor(0x1a, 0x1a, 0x1a)
BLUE = RGBColor(0x0b, 0x3d, 0x91)
NAVY = RGBColor(0x1f, 0x38, 0x64)


def style_run(run, size=10.5, bold=False, color=None, font=FONT):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color or DARK
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn('w:rFonts'))
    if rFonts is None:
        rFonts = rPr.makeelement(qn('w:rFonts'), {})
        rPr.append(rFonts)
    for attr in ('w:eastAsia', 'w:ascii', 'w:hAnsi'):
        rFonts.set(qn(attr), font)


def add_rich(p, text, size=10.5, base_bold=False):
    for part in re.split(r'(\*\*.*?\*\*)', text):
        if not part:
            continue
        if part.startswith('**') and part.endswith('**'):
            style_run(p.add_run(part[2:-2]), size, True)
        else:
            style_run(p.add_run(part), size, base_bold)


def _split_row(line):
    s = line.strip()
    if s.startswith('|'):
        s = s[1:]
    if s.endswith('|'):
        s = s[:-1]
    return [c.strip() for c in s.split('|')]


def _is_sep(cells):
    return all(re.fullmatch(r':?-{2,}:?', c) for c in cells if c != '')


def add_table(doc, rows):
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.LEFT
    for ri, row in enumerate(rows):
        for ci in range(ncol):
            txt = row[ci] if ci < len(row) else ''
            cell = t.cell(ri, ci)
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.25
            style_run(p.add_run(txt), 9.5, bold=(ri == 0),
                      color=NAVY if ri == 0 else None)
    return t


def build(md_path, docx_path):
    lines = open(md_path, encoding='utf-8').read().splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = sec.right_margin = Cm(2.0)
    doc.styles['Normal'].font.name = FONT
    doc.styles['Normal'].font.size = Pt(10.5)

    i, n = 0, len(lines)
    while i < n:
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        # 表格块：连续的 | ... | 行
        if line.lstrip().startswith('|'):
            block = []
            while i < n and lines[i].strip().startswith('|'):
                block.append(lines[i].strip())
                i += 1
            rows = [_split_row(b) for b in block]
            rows = [r for r in rows if not _is_sep(r)]
            if rows:
                add_table(doc, rows)
                doc.add_paragraph()
            continue

        if line.startswith('# '):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(6)
            style_run(p.add_run(line[2:].strip()), 18, True)
        elif line.startswith('## '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(16)
            p.paragraph_format.space_after = Pt(6)
            style_run(p.add_run(line[3:].strip()), 13, True, BLUE)
        elif line.startswith('### '):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(4)
            style_run(p.add_run(line[4:].strip()), 11.5, True, NAVY)
        elif line.startswith('- '):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.75)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.4
            add_rich(p, '· ' + line[2:].strip())
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(8)
            p.paragraph_format.line_spacing = 1.5
            p.paragraph_format.first_line_indent = Cm(0)
            add_rich(p, line.strip())
        i += 1

    doc.save(docx_path)
    print('saved:', docx_path)


if __name__ == '__main__':
    build(sys.argv[1], sys.argv[2])
