#!/usr/bin/env python3
"""Render English Markdown deliverables to submission-ready PDFs (D-drive only)."""
import base64
import html
import re
from pathlib import Path

import pymupdf as fitz

ROOT = Path("D:/workout/2026-12-29-11-07-46")
RESULTS = ROOT / "results"

CSS = """
@page { size: A4; margin: 54pt 54pt 54pt 54pt; }
body { font-family: Arial, Helvetica, sans-serif; font-size: 9.6pt; line-height: 1.38; color: #1a1a1a; }
h1 { font-size: 17pt; color: #12365a; margin-top: 0pt; margin-bottom: 8pt; }
h2 { font-size: 13pt; color: #12365a; margin-top: 14pt; margin-bottom: 6pt; border-bottom: 0.5pt solid #c8d4e0; }
h3 { font-size: 11pt; color: #1f4e79; margin-top: 11pt; margin-bottom: 4pt; }
p { margin: 4pt 0pt; }
.item { margin: 3pt 0pt; }
ul, ol { margin: 4pt 0pt; }
li { margin: 2pt 0pt; }
table { border-collapse: collapse; width: 100%; font-size: 8.8pt; margin: 6pt 0pt; }
th, td { border: 0.5pt solid #b8c4d0; padding: 3pt 5pt; text-align: left; }
th { background-color: #eaf0f6; font-weight: bold; }
code { font-family: "Courier New", monospace; font-size: 8.5pt; background-color: #f2f4f7; }
pre { font-family: "Courier New", monospace; font-size: 7.6pt; background-color: #f5f7fa; padding: 6pt; }
blockquote { border-left: 2pt solid #2e6da4; margin: 6pt 0pt; padding: 4pt 8pt; background-color: #f4f8fc; }
hr { border-top: 0.5pt solid #c8d4e0; margin: 8pt 0pt; }
a { color: #1f5fa8; }
.caption { font-size: 8.5pt; color: #555555; text-align: center; }
.figure { text-align: center; margin: 8pt 0pt; }
"""

FIG_ANCHORS = {
    "The overall pipeline is shown in Figure 1": (
        "fig01_pan_tompkins_pipeline.png",
        "Figure 1  Pan-Tompkins pipeline stage signals versus expert annotations (record 208, MLII lead)",
    ),
    "With reference to Figure 2 (confusion matrix)": (
        "fig04_confusion_matrix.png",
        "Figure 2  Row-normalized confusion matrix of the best model on the test set",
    ),
    "Figure 3 shows the top-ranked features": (
        "fig05_feature_importance.png",
        "Figure 3  Top-20 feature importance ranking (Random Forest)",
    ),
    "where `S = 5.8555`": (
        "fig06_fixed_point_sweep.png",
        "Figure 4  Fixed-point feature sensitivity curve versus floating-point baseline",
    ),
}


def inline(text: str) -> str:
    s = html.escape(text.replace("\\|", "|"))
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def is_sep(line: str) -> bool:
    return bool(re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", line)) and "-" in line


def split_row(line: str):
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", s)]


def figure_html(filename: str, caption: str) -> str:
    data = base64.b64encode((RESULTS / filename).read_bytes()).decode("ascii")
    return (
        f'<div class="figure"><img src="data:image/png;base64,{data}" width="450"/>'
        f'<p class="caption">{html.escape(caption)}</p></div>'
    )


def render(md_lines: list[str], cover: bool = False) -> str:
    out = []
    i = 0
    inserted = set()
    # On the cover page, stop right after the metadata table
    cover_end = None
    if cover:
        for idx, ln in enumerate(md_lines):
            if ln.strip() == "---":
                cover_end = idx
                break

    while i < len(md_lines):
        if cover_end is not None and i > cover_end:
            break
        line = md_lines[i]
        s = line.strip()
        if not s or s == "---":
            if s == "---":
                out.append("<hr/>")
            i += 1
            continue

        # Insert figure before the anchor paragraph
        for key, (fn, cap) in FIG_ANCHORS.items():
            if key in s and key not in inserted:
                inserted.add(key)
                out.append(figure_html(fn, cap))

        m = re.match(r"^(#{1,4})\s+(.+)$", s)
        if m:
            lvl, txt = len(m.group(1)), inline(m.group(2))
            out.append(f"<h{lvl}>{txt}</h{lvl}>")
            i += 1
            continue

        if s.startswith("```"):
            lang = s[3:].strip()
            i += 1
            block = []
            while i < len(md_lines) and not md_lines[i].strip().startswith("```"):
                block.append(html.escape(md_lines[i]))
                i += 1
            i += 1
            out.append(f'<pre data-lang="{html.escape(lang)}">' + "\n".join(block) + "</pre>")
            continue

        if s.startswith("|") and i + 1 < len(md_lines) and is_sep(md_lines[i + 1]):
            headers = split_row(s)
            i += 2
            rows = []
            while i < len(md_lines) and md_lines[i].strip().startswith("|"):
                rows.append(split_row(md_lines[i]))
                i += 1
            th = "".join(f"<th>{inline(c)}</th>" for c in headers)
            body = "".join(
                "<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
                for r in rows
            )
            out.append(f"<table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>")
            continue

        if s.startswith(">"):
            buf = []
            while i < len(md_lines) and md_lines[i].strip().startswith(">"):
                buf.append(md_lines[i].strip()[1:].strip())
                i += 1
            out.append("<blockquote>" + inline(" ".join(buf)) + "</blockquote>")
            continue

        if re.match(r"^[-*]\s+", s) or re.match(r"^\d+\.\s+", s):
            ordered = bool(re.match(r"^\d+\.\s+", s))
            items = []
            while i < len(md_lines):
                cur = md_lines[i].strip()
                mo = re.match(r"^(\d+\.|-|\*)\s+(.+)$", cur)
                if not mo or bool(re.match(r"^\d+\.\s+", cur)) != ordered:
                    break
                items.append(mo.group(2))
                i += 1
            if ordered:
                out.append("<ol>" + "".join(f"<li>{inline(t)}</li>" for t in items) + "</ol>")
            else:
                # Academic report style: parenthesized numbering, no round bullet dots
                out.append("".join(
                    f"<p class='item'>({k}) {inline(t)}</p>"
                    for k, t in enumerate(items, 1)
                ))
            continue

        # Regular paragraph (join continuation lines)
        buf = [s]
        i += 1
        while i < len(md_lines):
            nxt = md_lines[i].strip()
            if not nxt or nxt == "---" or nxt.startswith(("#", "|", ">", "```")):
                break
            if re.match(r"^(\d+\.|-|\*)\s+", nxt):
                break
            buf.append(nxt)
            i += 1
        out.append("<p>" + inline(" ".join(buf)) + "</p>")

    return "<html><head><style>" + CSS + "</style></head><body>" + "\n".join(out) + "</body></html>"


def rectfn(rect_num, filled):
    page = fitz.paper_rect("a4")
    return page, page + (54, 54, -54, -54), fitz.Matrix(1, 1)


def story_to_doc(html_text: str) -> fitz.Document:
    story = fitz.Story(html=html_text)
    return story.write_with_links(rectfn)


def add_page_numbers(doc: fitz.Document, start: int = 1):
    for idx, page in enumerate(doc):
        num = start + idx
        page.insert_text(
            (page.rect.width - 80, page.rect.height - 28),
            str(num),
            fontsize=9,
            fontname="helv",
            color=(0.45, 0.45, 0.45),
        )


def build(md_path: Path, pdf_path: Path, with_cover: bool = False):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    result = fitz.open()
    if with_cover:
        cover_lines = lines[: lines.index("---") + 1]
        cover_doc = story_to_doc(render(cover_lines, cover=True))
        # Center the cover vertically on its own page
        result.insert_pdf(cover_doc)
        body_lines = lines[lines.index("---") + 1 :]
        body_doc = story_to_doc(render(body_lines))
        result.insert_pdf(body_doc)
        # Cover page unnumbered; body starts at page 1
        for idx in range(1, len(result)):
            page = result[idx]
            page.insert_text(
                (page.rect.width - 80, page.rect.height - 28),
                str(idx),
                fontsize=9,
                fontname="helv",
                color=(0.45, 0.45, 0.45),
            )
    else:
        body_doc = story_to_doc(render(lines))
        result.insert_pdf(body_doc)
        add_page_numbers(result, start=1)

    result.set_metadata({
        "title": pdf_path.stem,
        "author": "BMSP Course Project",
        "subject": "MIT-BIH Arrhythmia Beat Classification",
    })
    result.save(pdf_path, garbage=4, deflate=True)
    print(f"{pdf_path.name}: {len(result)} pages, {pdf_path.stat().st_size} bytes")
    result.close()


if __name__ == "__main__":
    build(ROOT / "docs/report.md", ROOT / "docs/BMSP_Project_Report.pdf", with_cover=True)
    build(ROOT / "README.md", ROOT / "docs/BMSP_Code_Documentation.pdf", with_cover=False)
