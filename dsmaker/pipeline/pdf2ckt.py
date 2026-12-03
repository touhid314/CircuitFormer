"""
Pipeline: PDF -> page images -> figure crops -> circuit-only images.

before using add poppler to path:
export POPPLER_PATH="$(pwd)/local_poppler/usr/bin"
export LD_LIBRARY_PATH="$(pwd)/local_poppler/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH}"
"$POPPLER_PATH/pdfinfo" -v    # should print version (works now)

example cli usage:
python pdf2ckt.py "original_books&papers/Fundamentals of Electric Circuits (5th Ed), Alexander, Sadiku.pdf"
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
from pathlib import Path

from pdf2img import extract_pdf_to_images
from img2fig import extract_figures_from_images
from fig2ckt import classify_circuit_image

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


def _filter_circuit_images(fig_dir: str) -> str:
    fig_path = Path(fig_dir)
    book_name = fig_path.parent.name if fig_path.name.lower() == "img2fig" else fig_path.name
    out_dir = os.path.join(BASE_DIR, "cktimg", book_name)
    os.makedirs(out_dir, exist_ok=True)

    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
    all_images = [
        os.path.join(fig_dir, name)
        for name in sorted(os.listdir(fig_dir))
        if name.lower().endswith(exts)
    ]
    if not all_images:
        print(f"[INFO] No figure images found in: {fig_dir}")
        return out_dir

    print(f"[INFO] Scanning {len(all_images)} figure crops in: {fig_dir}")
    kept = 0
    for idx, image_path in enumerate(all_images, start=1):
        print(f"[INFO] ({idx}/{len(all_images)}) Checking: {image_path}")
        result = classify_circuit_image(image_path)
        if result.get("is_circuit") == "yes":
            dest = os.path.join(out_dir, os.path.basename(image_path))
            if not os.path.exists(dest):
                shutil.copy2(image_path, dest)
            kept += 1
            print(f"[KEEP] {dest}")
        else:
            print(f"[SKIP] {image_path}")

    print(f"[DONE] Circuit images kept: {kept}")
    return out_dir


def pdf_to_circuit_images(pdf_path: str, poppler_path: str | None = None) -> str:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    print("[STEP 1] PDF -> page images")
    page_images = extract_pdf_to_images(pdf_path, poppler_path=poppler_path)
    if not page_images:
        raise RuntimeError("No page images generated.")

    pages_dir = os.path.dirname(page_images[0])

    print("[STEP 2] Page images -> figure crops")
    fig_dir = extract_figures_from_images(pages_dir)
    if not fig_dir:
        raise RuntimeError("No figure directory produced.")

    print("[STEP 3] Figure crops -> circuit-only images")
    return _filter_circuit_images(fig_dir)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract circuit images from a PDF (pages -> figure crops -> circuit-only)."
    )
    parser.add_argument(
        "pdf_path",
        help="Path to the input PDF.",
    )
    parser.add_argument(
        "--poppler-path",
        dest="poppler_path",
        help="Optional path to Poppler binaries (directory containing pdfinfo/pdftocairo). "
        "If omitted, POPPLER_PATH env var or PATH will be used.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        out_dir = pdf_to_circuit_images(args.pdf_path, poppler_path=args.poppler_path)
    except Exception as exc:  # noqa: BLE001 - surface any failure
        print(f"[ERROR] {exc}")
        return 1

    print(f"[DONE] Circuit images saved under: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
