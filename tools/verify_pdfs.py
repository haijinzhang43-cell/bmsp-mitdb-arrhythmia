#!/usr/bin/env python3
"""Verify submitted PDFs: text integrity, English-only, figures, and page previews."""
import re
from pathlib import Path

import pymupdf as fitz

ROOT = Path("D:/workout/2026-12-29-11-07-46")
DOCS = ROOT / "docs"
PREV = ROOT / "tools" / "preview"
PREV.mkdir(exist_ok=True)

for name, required in [
    ("BMSP_Project_Report.pdf", ["0.9843", "0.9516", "0.4511", "0.4320", "Figure 1", "Figure 4", "Student ID"]),
    ("BMSP_Code_Documentation.pdf", ["0.9843", "0.9516", "0.4511", "python run_experiment.py", "MIT-BIH"]),
]:
    doc = fitz.open(DOCS / name)
    text = "\n".join(p.get_text() for p in doc)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    imgs = sum(len(p.get_images()) for p in doc)
    missing = [k for k in required if k not in text]
    print(f"=== {name} ===")
    print(f"pages={len(doc)} chars={len(text)} images={imgs} cjk_chars={len(cjk)} missing={missing}")
    print("page_chars:", [len(p.get_text()) for p in doc])
    assert not cjk, f"Chinese characters found in {name}"
    assert not missing, f"Missing required strings in {name}: {missing}"
    for idx in ([0, 1, 5, 8] if name.startswith("BMSP_Project") else [0, 2]):
        if idx < len(doc):
            pix = doc[idx].get_pixmap(dpi=110)
            out = PREV / f"{name.replace('.pdf', '')}_p{idx+1}.png"
            pix.save(out)
            print("preview:", out)
    doc.close()
