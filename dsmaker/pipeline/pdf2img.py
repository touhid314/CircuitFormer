"""
Convert a PDF book into per-page PNG images.

Requirements:
  - pdf2image (pip)
  - Poppler (for pdf2image), with POPPLER_PATH set to Poppler's bin directory
"""

from __future__ import annotations

import os
from typing import List
import logging
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

from pdf2image import convert_from_path, pdfinfo_from_path
from pdf2image.exceptions import PDFPageCountError, PDFInfoNotInstalledError

from paths import DATA_ROOT

DEFAULT_OUTPUTS_DIR = str(DATA_ROOT / "temp")


def _get_book_name(pdf_path: str) -> str:
    return os.path.splitext(os.path.basename(pdf_path))[0]


def _list_existing_images(output_dir: str) -> List[str]:
    if not os.path.isdir(output_dir):
        return []
    images = [
        os.path.join(output_dir, name)
        for name in sorted(os.listdir(output_dir))
        if name.lower().endswith(".png")
    ]
    return images


def _find_pdfinfo(poppler_path: str | None) -> str | None:
    exe = "pdfinfo.exe" if os.name == "nt" else "pdfinfo"
    if poppler_path:
        candidate = os.path.join(poppler_path, exe)
        if os.path.isfile(candidate):
            return candidate
    return shutil.which(exe)


def _ensure_poppler_available(poppler_path: str | None) -> None:
    """
    Raise a clear error if Poppler binaries (pdfinfo) are missing.
    """
    if _find_pdfinfo(poppler_path):
        return
    raise RuntimeError(
        "Poppler (pdfinfo) is not installed or not on PATH. "
        "Install Poppler (e.g., `sudo apt-get install poppler-utils` on Debian/Ubuntu, "
        "`brew install poppler` on macOS, or download the Windows binaries), "
        "and set POPPLER_PATH to Poppler's bin directory if needed."
    )


def extract_pdf_to_images(
    pdf_path: str,
    outputs_root: str = DEFAULT_OUTPUTS_DIR,
    poppler_path: str | None = None,
    num_workers: int = 1,
) -> List[str]:
    """
    Convert a PDF into per-page PNGs under outputs/<book_name>/.

    If outputs/<book_name>/ already exists, the function skips conversion and
    returns the existing PNGs.
    """
    logger = logging.getLogger(__name__)

    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if poppler_path is None:
        poppler_path = os.getenv("POPPLER_PATH")

    book_name = _get_book_name(pdf_path)
    output_dir = os.path.join(outputs_root, book_name, "pdf2img")

    existing = _list_existing_images(output_dir)
    if existing:
        logger.info("Images already exist for '%s'. Skipping extraction.", book_name)
        return existing

    os.makedirs(output_dir, exist_ok=True)

    try:
        _ensure_poppler_available(poppler_path)
        info = pdfinfo_from_path(pdf_path, poppler_path=poppler_path)
        total_pages = int(info.get("Pages", 0))
        if total_pages <= 0:
            raise RuntimeError(f"No pages found in PDF: {pdf_path}")
    except PDFInfoNotInstalledError as e:
        raise RuntimeError(
            "Poppler is required for PDF processing but was not found. "
            "Install Poppler (e.g., `sudo apt-get install poppler-utils` on Debian/Ubuntu, "
            "`brew install poppler` on macOS, or download the Windows package) and ensure "
            "the `pdfinfo` binary is on PATH or set POPPLER_PATH to its bin directory."
        ) from e
    except PDFPageCountError as e:
        try:
            with open(pdf_path, "r", encoding="utf-8", errors="ignore") as f:
                first_line = f.readline().strip()
            if first_line.startswith("version https://git-lfs.github.com/spec/"):
                raise RuntimeError(
                    f"The file at '{pdf_path}' is a Git LFS pointer, "
                    "not an actual PDF. Run 'git lfs pull' to fetch the real file "
                    "from the remote repository."
                ) from e
        except OSError:
            pass

        raise RuntimeError(
            f"Unable to read PDF pages from '{pdf_path}'. "
            "Ensure it is a valid, non-empty PDF file."
        ) from e

    image_paths: List[str] = []
    logger.info("Starting PDF extraction: %s pages -> %s", total_pages, output_dir)
    print(f"[pdf2img] Rendering {total_pages} page(s) to {output_dir}")

    # Higher DPI improves diagram rendering fidelity at the cost of speed/size.
    render_dpi = 300

    def _render_page(page: int) -> tuple[int, str]:
        try:
            images = convert_from_path(
                pdf_path,
                fmt="png",
                poppler_path=poppler_path,
                dpi=render_dpi,
                use_pdftocairo=True,
                first_page=page,
                last_page=page,
                thread_count=max(1, num_workers),
            )
        except PDFPageCountError as e:
            raise RuntimeError(
                f"Failed while rendering page {page} from '{pdf_path}'."
            ) from e

        if not images:
            raise RuntimeError(f"No image returned for page {page} of '{pdf_path}'.")

        image_path = os.path.join(output_dir, f"page_{page:04d}.png")
        images[0].save(image_path, "PNG")
        return page, image_path

    worker_count = max(1, int(num_workers or 1))
    if worker_count == 1:
        for page in range(1, total_pages + 1):
            page_num, image_path = _render_page(page)
            image_paths.append(image_path)
            logger.info("Saved page %d/%d -> %s", page_num, total_pages, image_path)
            print(f"[pdf2img] Saved page {page_num}/{total_pages}: {image_path}")
    else:
        print(f"[pdf2img] Using {worker_count} threads for rendering.")
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = {executor.submit(_render_page, page): page for page in range(1, total_pages + 1)}
            results = []
            for future in as_completed(futures):
                page_num, image_path = future.result()
                results.append((page_num, image_path))
                logger.info("Saved page %d/%d -> %s", page_num, total_pages, image_path)
                print(f"[pdf2img] Saved page {page_num}/{total_pages}: {image_path}")
            # Sort to maintain page order
            for _, path in sorted(results, key=lambda x: x[0]):
                image_paths.append(path)

    logger.info("Extracted %d pages to %s", len(image_paths), output_dir)
    print(f"[pdf2img] Done. Extracted {len(image_paths)} pages to {output_dir}")
    return image_paths


__all__ = ["extract_pdf_to_images"]


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    test_pdf = r"data\mydataset\analog_books\Fundamentals of Electric Circuits (5th Ed)(gnv64).pdf"
    extracted = extract_pdf_to_images(test_pdf)
    print(f"Sample run complete. Extracted {len(extracted)} images.")
