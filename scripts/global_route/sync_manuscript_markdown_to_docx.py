from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Pt


ROOT = Path(r"최종\03_논문투고할것_정리본\01_원고초안")


def set_korean_font(run, font_name: str = "Malgun Gothic") -> None:
    run.font.name = font_name
    r = run._element
    r.rPr.rFonts.set(qn("w:eastAsia"), font_name)


def md_to_docx(md_path: Path, docx_path: Path) -> None:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Aptos"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Malgun Gothic")
    style.font.size = Pt(10.5)

    lines = md_path.read_text(encoding="utf-8").splitlines()

    for raw in lines:
        line = raw.rstrip()
        if not line:
            doc.add_paragraph("")
            continue

        if line.startswith("### "):
            p = doc.add_paragraph()
            p.style = doc.styles["Heading 3"]
            run = p.add_run(line[4:])
            set_korean_font(run)
            continue
        if line.startswith("## "):
            p = doc.add_paragraph()
            p.style = doc.styles["Heading 2"]
            run = p.add_run(line[3:])
            set_korean_font(run)
            continue
        if line.startswith("# "):
            p = doc.add_paragraph()
            p.style = doc.styles["Heading 1"]
            run = p.add_run(line[2:])
            set_korean_font(run)
            continue
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            run = p.add_run(line[2:])
            set_korean_font(run)
            continue
        if line.startswith("|"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(line)
            set_korean_font(run, "Consolas")
            run.font.size = Pt(9.5)
            continue

        p = doc.add_paragraph()
        run = p.add_run(line)
        set_korean_font(run)

    doc.save(docx_path)


def main() -> None:
    targets = [
        ("02_논문투고초안_full_draft.md", "01_논문투고초안_full_draft.docx"),
        ("23_submission_figure_captions_2026-04-03.md", "23_submission_figure_captions_2026-04-03.docx"),
        ("24_submission_table_captions_2026-04-03.md", "24_submission_table_captions_2026-04-03.docx"),
    ]
    for md_name, docx_name in targets:
        md_to_docx(ROOT / md_name, ROOT / docx_name)
        print(f"SYNCED: {ROOT / docx_name}")


if __name__ == "__main__":
    main()
