"""
Inspect a circuit entry by id: print metadata, netlist, and basic image info.

Usage:
  python inspect_circuit.py ckt_51632513
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

DATASET_ROOT = Path("ckt_dataset")
INDEX_PATH = DATASET_ROOT / "index.jsonl"


def derive_page_image_from_crop(img_path: Path) -> Path | None:
    """
    Best-effort: given a crop like
      cktimg/<book>/page_0080_det002.png
    return temp/<book>/pdf2img/page_0080.png
    """
    if "cktimg" not in img_path.parts:
        return None
    try:
        idx = img_path.parts.index("cktimg")
        book = img_path.parts[idx + 1]
        stem = img_path.stem
        page_stub = stem.split("_det")[0]  # page_0080
        return Path("temp") / book / "pdf2img" / f"{page_stub}.png"
    except Exception:
        return None


def load_index(index_path: Path) -> list[dict]:
    if not index_path.is_file():
        raise FileNotFoundError(f"index file not found: {index_path}")
    records = []
    with index_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARN] skipping malformed line: {line[:80]}...", file=sys.stderr)
    return records


def find_record(records: list[dict], circuit_id: str) -> dict | None:
    for rec in records:
        if rec.get("id") == circuit_id:
            return rec
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect a circuit dataset entry by id.")
    parser.add_argument("circuit_id", help='e.g., "ckt_51632513"')
    args = parser.parse_args()

    try:
        index_records = load_index(INDEX_PATH)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    record = find_record(index_records, args.circuit_id)
    if not record:
        print(f"id not found in index: {args.circuit_id}", file=sys.stderr)
        return 1

    image_path = Path(record["image"])
    netlist_path = Path(record["netlist"])
    metadata_path = Path(record["metadata"])
    source_image_path = Path(record["source_image"]) if record.get("source_image") else None
    derived_page_path = derive_page_image_from_crop(source_image_path) if source_image_path else None

    print(f"ID:       {args.circuit_id}")
    print(f"Image:    {image_path} {'(missing)' if not image_path.is_file() else ''}")
    print(f"Netlist:  {netlist_path} {'(missing)' if not netlist_path.is_file() else ''}")
    print(f"Metadata: {metadata_path} {'(missing)' if not metadata_path.is_file() else ''}")
    if source_image_path:
        missing_note = "(missing)" if not source_image_path.is_file() else ""
        print(f"Source page: {source_image_path} {missing_note}")
    if derived_page_path:
        missing_note = "(missing)" if not derived_page_path.is_file() else ""
        print(f"PDF page:    {derived_page_path} {missing_note}")

    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        print("\nMetadata:")
        print(json.dumps(metadata, indent=2))

    if netlist_path.is_file():
        print("\nNetlist:")
        print(netlist_path.read_text(encoding="utf-8").strip())

    if image_path.is_file():
        with Image.open(image_path) as img:
            print(f"\nImage info: format={img.format}, size={img.size}, mode={img.mode}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
