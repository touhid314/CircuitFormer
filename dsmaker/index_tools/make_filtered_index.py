"""
Re-filter an index to ensure all netlists only use allowed element initials.
Default allowed letters: CDEFGHIKLMQRSVW.
Writes a cleaned JSONL index and reports counts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Set, Tuple

DEFAULT_ALLOWED = set("CDEFGHIKLMQRSVW")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clean index entries by allowed element initials.")
    ap.add_argument("--dataset-root", type=Path, default=Path("."), help="Dataset root containing netlists.")
    ap.add_argument("--input-index", type=Path, default=None, help="Input index JSONL (default: index_filtered.jsonl).")
    ap.add_argument(
        "--output-index",
        type=Path,
        default=None,
        help="Output cleaned index JSONL (default: index_filtered_clean.jsonl).",
    )
    ap.add_argument("--allowed", type=str, default="".join(sorted(DEFAULT_ALLOWED)), help="Allowed element initials.")
    ap.add_argument("--no-skip-title", action="store_true", help="Do not skip the first non-comment line (title).")
    return ap.parse_args()


def _line_element_initial(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped[0] in {".", "*", ";", "+", "#", "!", "$"}:
        return None
    token = stripped.split()[0]
    if not token:
        return None
    ch = token[0].upper()
    return ch if ch.isalpha() else None


def resolve_netlist_path(dataset_root: Path, netlist_rel: str) -> Optional[Path]:
    rel = Path(netlist_rel)
    candidates = []
    if rel.is_absolute():
        candidates.append(rel)
    else:
        candidates.append(dataset_root / rel)
        if rel.parts and rel.parts[0] == dataset_root.name:
            candidates.append(dataset_root / Path(*rel.parts[1:]))
        candidates.append(dataset_root.parent / rel)
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def netlist_allowed(path: Path, allowed: Set[str], skip_title: bool = True) -> Tuple[bool, Set[str]]:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except FileNotFoundError:
        return False, set()

    seen: Set[str] = set()
    title_skipped = not skip_title
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(("*", ";")):
            continue

        initial = _line_element_initial(stripped)

        if skip_title and not title_skipped:
            if initial is None:
                title_skipped = True
                continue
            title_skipped = True

        if initial is None:
            continue

        seen.add(initial)
        if initial not in allowed:
            return False, seen
    return True, seen


def clean_index(dataset_root: Path, input_index: Path, output_index: Path, allowed: Set[str], skip_title: bool = True) -> dict:
    kept = 0
    rejected = 0
    missing = 0
    total = 0
    output_index.parent.mkdir(parents=True, exist_ok=True)

    with input_index.open() as fin, output_index.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                rejected += 1
                continue
            net_rel = rec.get("netlist")
            if not net_rel:
                rejected += 1
                continue
            net_path = resolve_netlist_path(dataset_root, net_rel)
            if net_path is None:
                missing += 1
                continue
            ok, _ = netlist_allowed(net_path, allowed, skip_title=skip_title)
            if not ok:
                rejected += 1
                continue
            fout.write(json.dumps(rec) + "\n")
            kept += 1

    return {"total": total, "kept": kept, "rejected": rejected, "missing": missing, "output": str(output_index)}


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root
    input_index = args.input_index or dataset_root / "index_filtered.jsonl"
    output_index = args.output_index or dataset_root / "index_filtered_clean.jsonl"
    allowed = {c.upper() for c in args.allowed}
    stats = clean_index(dataset_root, input_index, output_index, allowed, skip_title=not args.no_skip_title)
    print(
        f"Processed {stats['total']} entries; kept {stats['kept']}, "
        f"rejected {stats['rejected']}, missing {stats['missing']}. "
        f"Wrote: {stats['output']}"
    )


if __name__ == "__main__":
    main()
