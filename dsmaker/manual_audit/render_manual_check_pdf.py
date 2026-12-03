from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
)


IMG_RE = re.compile(r'<img\s+src="([^"]+)"[^>]*alt="([^"]*)"[^>]*>', re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render the manual-check notebook as a PDF.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("further_manual_check/further_manual_check.ipynb"),
        help="Path to the source notebook.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("further_manual_check/further_manual_check.pdf"),
        help="Path to the output PDF.",
    )
    return parser.parse_args()


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="NotebookBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            alignment=TA_LEFT,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NotebookBullet",
            parent=styles["NotebookBody"],
            leftIndent=12,
            bulletIndent=0,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NotebookH1",
            parent=styles["Heading1"],
            fontSize=18,
            leading=22,
            spaceBefore=6,
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NotebookH2",
            parent=styles["Heading2"],
            fontSize=15,
            leading=18,
            spaceBefore=10,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NotebookH3",
            parent=styles["Heading3"],
            fontSize=12,
            leading=15,
            spaceBefore=8,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NotebookH4",
            parent=styles["Heading4"],
            fontSize=10,
            leading=13,
            spaceBefore=6,
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="NotebookCode",
            parent=styles["Code"],
            fontName="Courier",
            fontSize=7,
            leading=9,
            backColor=colors.whitesmoke,
            borderColor=colors.lightgrey,
            borderWidth=0.5,
            borderPadding=6,
            leftIndent=6,
            rightIndent=6,
            spaceBefore=4,
            spaceAfter=8,
        )
    )
    return styles


def escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def paragraph_from_line(line: str, styles) -> Paragraph | None:
    stripped = line.strip()
    if not stripped:
        return None

    heading_match = HEADING_RE.match(stripped)
    if heading_match:
        level = len(heading_match.group(1))
        text = escape_html(heading_match.group(2))
        style_name = {
            1: "NotebookH1",
            2: "NotebookH2",
            3: "NotebookH3",
            4: "NotebookH4",
        }.get(level, "NotebookBody")
        return Paragraph(text, styles[style_name])

    if stripped.startswith("- "):
        bullet_text = escape_html(stripped[2:])
        return Paragraph(bullet_text, styles["NotebookBullet"], bulletText="•")

    if stripped.startswith("|") and stripped.endswith("|"):
        return Paragraph(f"<font name='Courier'>{escape_html(stripped)}</font>", styles["NotebookBody"])

    return Paragraph(escape_html(stripped), styles["NotebookBody"])


def add_image_flowables(flowables: list, matches: list[tuple[str, str]], base_dir: Path, available_width: float) -> None:
    max_width = available_width
    max_height = 7.2 * inch

    for src, alt in matches:
        image_path = (base_dir / src).resolve()
        if not image_path.exists():
            flowables.append(Paragraph(f"Missing image: {escape_html(src)}", build_styles()["NotebookBody"]))
            flowables.append(Spacer(1, 0.08 * inch))
            continue

        flowables.append(Paragraph(escape_html(alt or src), build_styles()["NotebookBody"]))
        image = Image(str(image_path))
        image._restrictSize(max_width, max_height)
        flowables.append(image)
        flowables.append(Spacer(1, 0.12 * inch))


def render_markdown_cell(source: str, base_dir: Path, styles, available_width: float) -> list:
    flowables: list = []
    lines = source.splitlines()
    in_code_block = False
    code_lines: list[str] = []

    for raw_line in lines:
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            if in_code_block:
                code_text = "\n".join(code_lines).rstrip()
                if code_text:
                    flowables.append(Preformatted(code_text, styles["NotebookCode"]))
                code_lines = []
                in_code_block = False
            else:
                in_code_block = True
            continue

        if in_code_block:
            code_lines.append(raw_line)
            continue

        if "<img " in raw_line:
            matches = IMG_RE.findall(raw_line)
            if matches:
                add_image_flowables(flowables, matches, base_dir, available_width)
            continue

        if stripped in {"<table>", "</table>"} or stripped.startswith("<tr") or stripped.startswith("</tr") or stripped.startswith("<td") or stripped.startswith("<th"):
            continue

        paragraph = paragraph_from_line(raw_line, styles)
        if paragraph is not None:
            flowables.append(paragraph)

    if code_lines:
        code_text = "\n".join(code_lines).rstrip()
        if code_text:
            flowables.append(Preformatted(code_text, styles["NotebookCode"]))

    flowables.append(Spacer(1, 0.08 * inch))
    return flowables


def render_notebook_to_pdf(input_path: Path, output_path: Path) -> None:
    notebook = json.loads(input_path.read_text(encoding="utf-8"))
    styles = build_styles()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=input_path.stem,
    )

    flowables: list = []
    available_width = A4[0] - doc.leftMargin - doc.rightMargin

    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "markdown":
            continue
        source = "".join(cell.get("source", []))
        flowables.extend(render_markdown_cell(source, input_path.parent, styles, available_width))
        if index != len(notebook.get("cells", [])) - 1:
            flowables.append(Spacer(1, 0.12 * inch))

    doc.build(flowables)


def main() -> None:
    args = parse_args()
    render_notebook_to_pdf(args.input.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
