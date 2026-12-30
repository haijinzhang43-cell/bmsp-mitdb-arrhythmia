#!/usr/bin/env python3
"""Replace round bullet dots in the Chinese draft DOCX with parenthesized numbering (1) (2)."""
import re
import shutil
import zipfile
from pathlib import Path

SRC = Path("D:/workout/2026-12-29-11-07-46/docs/实验报告.docx")
DOCX = SRC.with_name("实验报告_标准格式.docx")
TMP = DOCX.with_suffix(".tmp.docx")

with zipfile.ZipFile(SRC, "r") as zin:
    doc = zin.read("word/document.xml").decode("utf-8")
    items = [(i, zin.getinfo(i), zin.read(i)) for i in zin.namelist()]

BULLET_NUMID = "2"
paragraph_re = re.compile(r"<w:p\b[^>]*>.*?</w:p>", re.S)
numpr_re = re.compile(r"<w:numPr>.*?</w:numPr>", re.S)

counter = 0
groups = 0
prev_bullet = False


def fix_paragraph(m):
    global counter, groups, prev_bullet
    p = m.group(0)
    if f'<w:numId w:val="{BULLET_NUMID}"/>' not in p:
        prev_bullet = False
        return p
    if not prev_bullet:
        counter = 0
        groups += 1
    counter += 1
    prev_bullet = True
    p = numpr_re.sub("", p, count=1)
    marker = (
        '<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:eastAsia="SimSun"/>'
        f'<w:b/></w:rPr><w:t xml:space="preserve">({counter}) </w:t></w:r>'
    )
    # Insert right after <w:pPr>...</w:pPr> if present, otherwise at start of paragraph
    ppr = re.search(r"<w:pPr>.*?</w:pPr>", p, re.S)
    if ppr:
        pos = ppr.end()
    else:
        pos = p.index(">") + 1
    return p[:pos] + marker + p[pos:]


new_doc = paragraph_re.sub(fix_paragraph, doc)
assert f'<w:numId w:val="{BULLET_NUMID}"/>' not in new_doc, "bullet numId still present"

with zipfile.ZipFile(TMP, "w", zipfile.ZIP_DEFLATED) as zout:
    for name, info, data in items:
        zout.writestr(info, new_doc.encode("utf-8") if name == "word/document.xml" else data)

if DOCX.exists():
    DOCX.unlink()
shutil.move(TMP, DOCX)
print(f"Replaced bullet dots with parenthesized numbering: {groups} groups, {counter} items")
