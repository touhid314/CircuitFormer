"""
Build a circuit dataset from either:
  1) A PDF book (PDF -> per-page images via pdf2img -> figure crops via img2fig ->
     circuit filtering via fig2ckt -> dataset build), or
  2) A folder of PDFs (each processed as above).

Outputs land in ckt_dataset/:
  index.jsonl
  images/<split>/<id>.png
  netlists/<split>/<id>.cir
  metadata/<split>/<id>.json

Run from the data/ workspace (paths in the index are relative to it, see paths.py):
  cd <cktformer>/data

example CLI:
  # Build from PDF
  LD_LIBRARY_PATH="../tools/local_poppler/usr/lib/x86_64-linux-gnu" \
  POPPLER_PATH="../tools/local_poppler/usr/bin" \
  python ../dsmaker/pipeline/ds_maker.py "original_books&papers/group1/303 Circuits (Elektor Electronics).pdf" --outputs-root temp --split train --poppler-path ../tools/local_poppler/usr/bin

  # Build from folder of PDFs
  LD_LIBRARY_PATH="../tools/local_poppler/usr/lib/x86_64-linux-gnu" \
  POPPLER_PATH="../tools/local_poppler/usr/bin" \
  python3 ../dsmaker/pipeline/ds_maker.py "original_books&papers/books wave 3" --outputs-root temp --split train --poppler-path ../tools/local_poppler/usr/bin

Defaults use all available logical CPUs for pdf2img, fig2ckt, and netlist steps. Override with
--pdf-threads, --fig-workers, and --workers if you need to throttle.


"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Event, Lock
from signal import signal, SIGINT
from typing import Dict, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from ckt2nl import image_to_netlists
from pdf2img import extract_pdf_to_images, DEFAULT_OUTPUTS_DIR as PDF_OUTPUTS_DIR
from img2fig import extract_figures_from_images
from fig2ckt import (
    classify_circuit_image,
    DEFAULT_MODEL as FIG2CKT_DEFAULT_MODEL,
    OLLAMA_HOST as FIG2CKT_HOST,
)


DATASET_ROOT = Path("ckt_dataset")
DEFAULT_SPLIT = "train"
RETRY_DELAY_SECONDS = 20
MAX_RETRIES = 3
PAUSE_EVERY = 5
PAUSE_SECONDS = 1
PROCESSED_LOG = DATASET_ROOT / "processed_sources.log"
CPU_COUNT = os.cpu_count() or 1
DEFAULT_PDF_THREADS = max(1, CPU_COUNT)
DEFAULT_FIG_WORKERS = max(1, CPU_COUNT)
DEFAULT_WORKERS = max(1, CPU_COUNT)
STOP_EVENT = Event()


def _handle_sigint(signum, frame) -> None:
    """
    Signal handler to request a graceful stop on Ctrl+C.
    """
    if not STOP_EVENT.is_set():
        print("\n[INFO] Ctrl+C received. Requesting graceful shutdown...")
        STOP_EVENT.set()
    else:
        print("\n[INFO] Ctrl+C received again. Exiting immediately.")
        raise KeyboardInterrupt


def _is_image_file(path: Path) -> bool:
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _list_image_files(root: Path) -> List[Path]:
    return sorted([p for p in root.iterdir() if _is_image_file(p)])


def _book_name_from_pdf(pdf_path: str) -> str:
    return Path(pdf_path).stem


def _existing_pdf_images(pdf_path: str, outputs_root: str | Path) -> List[Path]:
    """
    Return existing pdf2img outputs for the given PDF, if present.
    """
    book_name = _book_name_from_pdf(pdf_path)
    images_dir = Path(outputs_root) / book_name / "pdf2img"
    if not images_dir.is_dir():
        return []
    return _list_image_files(images_dir)


def _ensure_dirs(split: str) -> Dict[str, Path]:
    images_dir = DATASET_ROOT / "images" / split
    netlists_dir = DATASET_ROOT / "netlists" / split
    metadata_dir = DATASET_ROOT / "metadata" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    netlists_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    return {
        "images": images_dir,
        "netlists": netlists_dir,
        "metadata": metadata_dir,
    }


def _write_index_line(index_path: Path, record: Dict) -> None:
    with index_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=True) + "\n")


def _append_processed_log(path: Path, source_image: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(source_image + "\n")


def _extract_book_and_page(image_path: Path) -> Dict[str, int | str | None]:
    book_name = image_path.parent.name
    page_num = None
    stem = image_path.stem
    if "page_" in stem:
        try:
            after = stem.split("page_", 1)[1]
            page_part = after.split("_", 1)[0]
            if page_part.isdigit():
                page_num = int(page_part)
        except ValueError:
            page_num = None
    return {"book": book_name, "page": page_num}


def _load_index_state(index_path: Path) -> tuple[set[int], set[str]]:
    """
    Return (used_ids, processed_source_images).
    used_ids: base numeric ids already present (from index).
    processed_source_images: set of source image paths recorded in the index/log.
    """
    used_ids: set[int] = set()
    processed_sources: set[str] = set()
    if not index_path.exists():
        pass
    else:
        with index_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue

                rec_id = rec.get("id", "")
                # Extract base numeric portion from ids like ckt_00000001 or ckt_00000001_02
                if rec_id.startswith("ckt_"):
                    try:
                        base_part = rec_id.split("_")[1]
                        used_ids.add(int(base_part))
                    except (IndexError, ValueError):
                        pass
                src_img = rec.get("source_image")
                if isinstance(src_img, str):
                    processed_sources.add(src_img)

    if PROCESSED_LOG.exists():
        with PROCESSED_LOG.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    processed_sources.add(line)
    return used_ids, processed_sources


def _generate_unique_id(used_ids: set[int]) -> int:
    """
    Generate a unique 8-digit ID not in used_ids.
    """
    while True:
        candidate = random.randint(10_000_000, 99_999_999)
        if candidate not in used_ids:
            return candidate


def _find_pdfs_in_dir(root: Path) -> List[Path]:
    """
    Return sorted list of PDFs directly inside the given directory.
    """
    if not root.is_dir():
        return []
    return sorted([p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"])


def build_dataset_from_folder(
    images_root: str,
    split: str = DEFAULT_SPLIT,
    image_paths: List[Path] | None = None,
    num_workers: int | None = None,
) -> None:
    images_root_path = Path(images_root)
    if image_paths is None:
        if not images_root_path.is_dir():
            raise FileNotFoundError(f"Images folder not found: {images_root}")
        image_paths = _list_image_files(images_root_path)
    else:
        image_paths = sorted([Path(p) for p in image_paths if _is_image_file(Path(p))])

    dirs = _ensure_dirs(split)
    index_path = DATASET_ROOT / "index.jsonl"
    if not index_path.exists():
        index_path.parent.mkdir(parents=True, exist_ok=True)

    if STOP_EVENT.is_set():
        print("[INFO] Stop requested. Aborting image processing.")
        return

    used_ids, processed_sources = _load_index_state(index_path)

    if not image_paths:
        print(f"[INFO] No images found in: {images_root}")
        return

    pending_images = [p for p in image_paths if str(p) not in processed_sources]
    if not pending_images:
        print(f"[INFO] No new images to process in: {images_root}")
        return

    image_order = {img: idx for idx, img in enumerate(pending_images, start=1)}
    total_images = len(pending_images)
    worker_count = max(1, num_workers or DEFAULT_WORKERS)
    print(f"[INFO] Processing {total_images} images from {images_root} with {worker_count} worker(s)")

    id_lock = Lock()
    io_lock = Lock()
    count_lock = Lock()
    processed_count = 0

    def process_image(img_path: Path) -> None:
        nonlocal processed_count
        if STOP_EVENT.is_set():
            return
        with io_lock:
            already_processed = str(img_path) in processed_sources
        if already_processed:
            print(f"[SKIP] Already processed: {img_path.name}")
            return

        netlists = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                netlists = image_to_netlists(str(img_path)) or []
                break
            except Exception as e:
                if STOP_EVENT.is_set():
                    return
                print(f"[WARN] API error on {img_path.name} (attempt {attempt}/{MAX_RETRIES}): {e}")
                if attempt >= MAX_RETRIES:
                    raise SystemExit("Max retries reached. Exiting.") from e
                time.sleep(RETRY_DELAY_SECONDS)

        if isinstance(netlists, dict):
            netlists = [netlists]
        elif not isinstance(netlists, list):
            netlists = [{"netlist": str(netlists), "desc": ""}]

        valid_items = []
        for item in netlists:
            net_raw = (item or {}).get("netlist")
            if net_raw is None:
                continue
            net_text = str(net_raw).strip()
            if not net_text or net_text.lower() == "null":
                continue
            desc_text = str((item or {}).get("desc", "")).strip()
            names_raw = (item or {}).get("name") or []
            if isinstance(names_raw, str):
                names_list = [names_raw]
            elif isinstance(names_raw, list):
                names_list = [str(n).strip() for n in names_raw if str(n).strip()]
            else:
                names_list = []
            valid_items.append((net_text, desc_text, names_list))

        if not valid_items:
            print(f"[SKIP] No valid netlist returned for {img_path.name}.")
            with io_lock:
                processed_sources.add(str(img_path))
                _append_processed_log(PROCESSED_LOG, str(img_path))
            return

        prefix = f"[INFO] ({image_order.get(img_path, '?')}/{total_images})"
        print(f"{prefix} {img_path.name} -> {len(valid_items)} circuit(s)")

        for net_text, desc_text, names_list in valid_items:
            with id_lock:
                base_numeric_id = _generate_unique_id(used_ids)
                used_ids.add(base_numeric_id)
            record_id = f"ckt_{base_numeric_id:08d}"

            out_image_path = dirs["images"] / f"{record_id}{img_path.suffix.lower()}"
            shutil.copy2(img_path, out_image_path)

            out_netlist_path = dirs["netlists"] / f"{record_id}.cir"
            out_meta_path = dirs["metadata"] / f"{record_id}.json"

            out_netlist_path.write_text(net_text, encoding="utf-8")

            source_info = _extract_book_and_page(img_path)
            metadata = {
                "id": record_id,
                "desc": desc_text,
                "names": names_list,
                "source": {
                    "book": source_info.get("book"),
                    "page": source_info.get("page"),
                },
            }
            out_meta_path.write_text(json.dumps(metadata, ensure_ascii=True, indent=2), encoding="utf-8")

            record = {
                "id": record_id,
                "split": split,
                "image": str(out_image_path),
                "netlist": str(out_netlist_path),
                "metadata": str(out_meta_path),
                "source_image": str(img_path),
            }
            with io_lock:
                _write_index_line(index_path, record)

        with io_lock:
            processed_sources.add(str(img_path))
            _append_processed_log(PROCESSED_LOG, str(img_path))

        should_pause = False
        with count_lock:
            processed_count += 1
            should_pause = processed_count % PAUSE_EVERY == 0
        if should_pause:
            print(f"[INFO] Processed {processed_count} requests; resting {PAUSE_SECONDS}s.")
            time.sleep(PAUSE_SECONDS)

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(process_image, img) for img in pending_images]
        try:
            for future in as_completed(futures):
                if STOP_EVENT.is_set():
                    break
                future.result()
        except KeyboardInterrupt:
            STOP_EVENT.set()
            print("\n[INFO] Ctrl+C detected. Attempting graceful shutdown...")
        finally:
            if STOP_EVENT.is_set():
                for f in futures:
                    f.cancel()

    print("[DONE] Dataset population complete.")


def _filter_circuit_figures(
    figures_dir: str,
    model: str = FIG2CKT_DEFAULT_MODEL,
    host: str = FIG2CKT_HOST,
    delete_non_circuit: bool = True,
    dest_dir: str | None = None,
    num_workers: int | None = None,
) -> List[Path]:
    """
    Run fig2ckt classification and keep only circuit schematics.
    If dest_dir is provided, copy kept images there and return destination Paths.
    """
    figures_path = Path(figures_dir)
    if not figures_path.is_dir():
        print(f"[INFO] Figures directory not found: {figures_dir}")
        return []

    image_paths = _list_image_files(figures_path)
    if not image_paths:
        print(f"[INFO] No figures found in: {figures_dir}")
        return []

    worker_count = max(1, num_workers or DEFAULT_FIG_WORKERS)
    print(f"[INFO] Classifying {len(image_paths)} figures with fig2ckt using {worker_count} worker(s)...")
    kept: List[Path] = []
    kept_lock = Lock()
    dest_path = Path(dest_dir) if dest_dir else None
    if dest_path:
        dest_path.mkdir(parents=True, exist_ok=True)

    image_order = {img_path: idx for idx, img_path in enumerate(image_paths, start=1)}

    def classify_and_handle(img_path: Path) -> None:
        if STOP_EVENT.is_set():
            return
        try:
            result = classify_circuit_image(str(img_path), model=model, host=host)
        except Exception as e:
            print(f"[WARN] fig2ckt failed on {img_path.name}: {e}")
            return

        is_circuit = str(result.get("is_circuit", "unknown")).lower()
        prefix = f"[{image_order.get(img_path, '?')}/{len(image_paths)}]"
        if is_circuit == "yes":
            target = img_path
            if dest_path:
                target = dest_path / img_path.name
                try:
                    shutil.copy2(img_path, target)
                except OSError as e:
                    print(f"[WARN] Failed to copy {img_path} to {target}: {e}")
                    return
            with kept_lock:
                kept.append(target)
            print(f"{prefix} [KEEP] {img_path.name}")
        elif is_circuit == "no":
            print(f"{prefix} [DROP] {img_path.name}")
            if delete_non_circuit:
                try:
                    img_path.unlink()
                except OSError as e:
                    print(f"[WARN] Failed to delete {img_path}: {e}")
        else:
            print(f"{prefix} [WARN] Unknown classification for {img_path.name}: {result}")

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(classify_and_handle, img_path) for img_path in image_paths]
        try:
            for future in as_completed(futures):
                if STOP_EVENT.is_set():
                    break
                future.result()
        except KeyboardInterrupt:
            STOP_EVENT.set()
            print("\n[INFO] Ctrl+C detected. Attempting graceful shutdown of fig2ckt...")
        finally:
            if STOP_EVENT.is_set():
                for f in futures:
                    f.cancel()

    print(f"[INFO] fig2ckt kept {len(kept)} figure(s).")
    return kept


def build_dataset_from_pdf(
    pdf_path: str,
    split: str = DEFAULT_SPLIT,
    outputs_root: str | None = None,
    poppler_path: str | None = None,
    fig_model: str = FIG2CKT_DEFAULT_MODEL,
    fig_host: str = FIG2CKT_HOST,
    pdf_threads: int | None = None,
    fig_workers: int | None = None,
    num_workers: int | None = None,
) -> None:
    """
    Full pipeline: PDF -> page images -> figure crops -> circuit filter -> dataset build.
    """
    outputs_root = outputs_root or PDF_OUTPUTS_DIR
    book_name = _book_name_from_pdf(pdf_path)
    final_fig_dir = Path("cktimg") / book_name
    existing_final_figs = _list_image_files(final_fig_dir) if final_fig_dir.is_dir() else []
    if STOP_EVENT.is_set():
        print("[INFO] Stop requested before processing PDF; exiting.")
        return

    if existing_final_figs:
        print(f"[INFO] Found existing circuit crops in {final_fig_dir}. Skipping pdf2img/img2fig/fig2ckt.")
        build_dataset_from_folder(
            str(final_fig_dir),
            split=split,
            image_paths=existing_final_figs,
            num_workers=num_workers,
        )
        return

    existing_pages = _existing_pdf_images(pdf_path, outputs_root)
    if existing_pages:
        print(f"[INFO] pdf2img output already exists for '{Path(pdf_path).name}'. Skipping conversion.")
        page_images = existing_pages
    else:
        if STOP_EVENT.is_set():
            print("[INFO] Stop requested before pdf2img; exiting.")
            return
        print(f"[INFO] Extracting PDF pages to images for: {pdf_path}")
        pdf_worker_count = max(1, pdf_threads or DEFAULT_PDF_THREADS)
        page_images = extract_pdf_to_images(
            pdf_path,
            outputs_root=outputs_root,
            poppler_path=poppler_path,
            num_workers=pdf_worker_count,
        )
    if not page_images:
        print(f"[INFO] No pages extracted from: {pdf_path}")
        return

    images_root = Path(page_images[0]).parent
    print(f"[INFO] Extracted {len(page_images)} pages into: {images_root}")

    if STOP_EVENT.is_set():
        print("[INFO] Stop requested before img2fig; exiting.")
        return

    figures_dir = extract_figures_from_images(str(images_root))
    if not figures_dir:
        print("[INFO] No figures extracted; stopping.")
        return

    kept_figures = _filter_circuit_figures(
        figures_dir,
        model=fig_model,
        host=fig_host,
        dest_dir=str(final_fig_dir),
        num_workers=fig_workers,
    )
    if not kept_figures:
        print("[INFO] No circuit figures kept after filtering; stopping.")
        return

    if STOP_EVENT.is_set():
        print("[INFO] Stop requested before netlist generation; exiting.")
        return

    build_dataset_from_folder(
        str(final_fig_dir),
        split=split,
        image_paths=kept_figures,
        num_workers=num_workers,
    )


if __name__ == "__main__":
    import argparse

    # Install SIGINT handler for graceful shutdowns
    signal(SIGINT, _handle_sigint)

    parser = argparse.ArgumentParser(description="Build circuit dataset from a PDF or a folder of PDFs.")
    parser.add_argument(
        "input_path",
        nargs="?",
        help="Path to a PDF file or a directory containing PDFs.",
    )
    parser.add_argument("--split", default=DEFAULT_SPLIT, help="Dataset split name (default: train).")
    parser.add_argument(
        "--outputs-root",
        default=PDF_OUTPUTS_DIR,
        help="Root directory for intermediate outputs when converting PDFs (default: temp under project).",
    )
    parser.add_argument(
        "--poppler-path",
        default=None,
        help="Optional Poppler binaries path for pdf2img.",
    )
    parser.add_argument(
        "--fig-model",
        default=FIG2CKT_DEFAULT_MODEL,
        help="Model name for fig2ckt classification.",
    )
    parser.add_argument(
        "--fig-host",
        default=FIG2CKT_HOST,
        help="Ollama host URL for fig2ckt classification.",
    )
    parser.add_argument(
        "--pdf-threads",
        type=int,
        default=DEFAULT_PDF_THREADS,
        help=f"Number of threads for pdf2img rendering (default: {DEFAULT_PDF_THREADS}).",
    )
    parser.add_argument(
        "--fig-workers",
        type=int,
        default=DEFAULT_FIG_WORKERS,
        help=f"Max concurrent fig2ckt classification requests (default: {DEFAULT_FIG_WORKERS}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Max concurrent image-to-netlist requests (default: {DEFAULT_WORKERS}).",
    )
    args = parser.parse_args()

    try:
        if args.input_path is None:
            raise SystemExit("Please provide a PDF path or a directory containing PDFs.")

        input_path = Path(args.input_path)
        if not input_path.exists():
            raise SystemExit(f"Input path not found: {args.input_path}")

        if input_path.is_file() and args.input_path.lower().endswith(".pdf"):
            build_dataset_from_pdf(
                args.input_path,
                split=args.split,
                outputs_root=args.outputs_root,
                poppler_path=args.poppler_path,
                fig_model=args.fig_model,
                fig_host=args.fig_host,
                pdf_threads=args.pdf_threads,
                fig_workers=args.fig_workers,
                num_workers=args.workers,
            )
        elif input_path.is_dir():
            pdfs = _find_pdfs_in_dir(input_path)
            if not pdfs:
                raise SystemExit(f"No PDF files found in directory: {args.input_path}")
            print(f"[INFO] Found {len(pdfs)} PDF(s) in {input_path}")
            for idx, pdf_path in enumerate(pdfs, start=1):
                if STOP_EVENT.is_set():
                    print("[INFO] Stop requested. Exiting before processing remaining PDFs.")
                    break
                print(f"[INFO] Processing PDF {idx}/{len(pdfs)}: {pdf_path.name}")
                build_dataset_from_pdf(
                    str(pdf_path),
                    split=args.split,
                    outputs_root=args.outputs_root,
                    poppler_path=args.poppler_path,
                    fig_model=args.fig_model,
                    fig_host=args.fig_host,
                    pdf_threads=args.pdf_threads,
                    fig_workers=args.fig_workers,
                    num_workers=args.workers,
                )
        else:
            raise SystemExit("Unsupported input. Provide a PDF file or a directory containing PDFs.")
    except KeyboardInterrupt:
        STOP_EVENT.set()
        print("\n[INFO] Ctrl+C received. Exiting.")
