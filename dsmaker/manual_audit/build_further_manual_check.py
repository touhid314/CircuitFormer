from __future__ import annotations

import argparse
import json
import random
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "data"  # cktformer/data
DEFAULT_INDEX = ROOT / "ckt_dataset" / "sim_valid_filtered_index.jsonl"
DEFAULT_OUTPUT = ROOT / "further_manual_check"
PAGE_PATTERN = re.compile(r"^(page_\d{4})_det\d+\.(png|jpg|jpeg)$", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample anchor circuits with a random seed, expand each sampled circuit "
            "to all circuits sharing the same source crop image, and build a manual "
            "review package."
        )
    )
    parser.add_argument("--index-path", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260404)
    return parser.parse_args()


def load_index(index_path: Path) -> list[dict]:
    entries: list[dict] = []
    with index_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                entries.append(json.loads(line))
    return entries


def relpath(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def notebook_rel(path: Path, output_dir: Path) -> str:
    return path.relative_to(output_dir).as_posix()


def format_number_list(numbers: list[int]) -> str:
    return ", ".join(f"{number:02d}" for number in numbers)


def markdown_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def resolve_source_page(original_source_image: Path) -> Path | None:
    try:
        relative_source = original_source_image.relative_to(ROOT / "cktimg")
    except ValueError:
        return None

    match = PAGE_PATTERN.match(original_source_image.name)
    if not match:
        return None

    page_stub = match.group(1)
    book_path = relative_source.parent
    for extension in ("png", "jpg", "jpeg"):
        candidate = ROOT / "temp" / book_path / "pdf2img" / f"{page_stub}.{extension}"
        if candidate.exists():
            return candidate
    return None


def build_source_groups(entries: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for entry in entries:
        grouped[entry["source_image"]].append(entry)
    return grouped


def select_anchor_groups(entries: list[dict], sample_size: int, seed: int) -> list[dict]:
    if sample_size > len(entries):
        raise ValueError(
            f"Requested sample size {sample_size} but only found {len(entries)} entries."
        )

    rng = random.Random(seed)
    selected_entries = rng.sample(entries, sample_size)
    grouped_entries = build_source_groups(entries)

    anchor_groups: list[dict] = []
    group_lookup: dict[str, dict] = {}
    for anchor_number, entry in enumerate(selected_entries, start=1):
        source_image = entry["source_image"]
        if source_image not in group_lookup:
            group_info = {
                "source_image": source_image,
                "anchor_numbers": [],
                "anchor_ids": [],
                "entries": grouped_entries[source_image],
            }
            group_lookup[source_image] = group_info
            anchor_groups.append(group_info)

        group_lookup[source_image]["anchor_numbers"].append(anchor_number)
        group_lookup[source_image]["anchor_ids"].append(entry["id"])

    display_counter = 1
    for group_index, group in enumerate(anchor_groups, start=1):
        display_numbers = list(
            range(display_counter, display_counter + len(group["entries"]))
        )
        group["group_index"] = group_index
        group["display_numbers"] = display_numbers
        group["display_label"] = format_number_list(display_numbers)
        display_counter += len(group["entries"])

        for member_display_number, entry in zip(display_numbers, group["entries"]):
            entry["_display_number"] = member_display_number
            entry["_is_anchor"] = entry["id"] in set(group["anchor_ids"])

    return anchor_groups


def build_image_table(image_cells: list[tuple[str, str, int]]) -> list[str]:
    header_html = "".join(f"<th>{label}</th>" for label, _, _ in image_cells)
    image_html = "".join(
        f"<td><img src=\"{markdown_escape(path)}\" alt=\"{label}\" width=\"{width}\"></td>"
        for label, path, width in image_cells
    )
    return [
        "<table>",
        f"<tr>{header_html}</tr>",
        f"<tr>{image_html}</tr>",
        "</table>",
    ]


def build_summary_table(groups: list[dict]) -> str:
    lines = [
        "| Display No. | Circuit IDs | Anchor No. | Shared Crop Count | Folder |",
        "| --- | --- | --- | --- | --- |",
    ]
    for group in groups:
        lines.append(
            "| {display_label} | {circuit_ids} | {anchor_numbers} | {group_size} | `{folder}` |".format(
                display_label=group["display_label"],
                circuit_ids=", ".join(circuit["id"] for circuit in group["circuits"]),
                anchor_numbers=format_number_list(group["anchor_numbers"]),
                group_size=len(group["circuits"]),
                folder=group["group_dir_local"],
            )
        )
    return "\n".join(lines)


def build_group_markdown(group: dict) -> str:
    first_circuit = group["circuits"][0]
    source = first_circuit["metadata"].get("source", {})

    lines = [
        f"## {group['display_label']}. {', '.join(circuit['id'] for circuit in group['circuits'])}",
        "",
        f"- Anchor sample no.: `{format_number_list(group['anchor_numbers'])}`",
        f"- Anchor circuit id(s): `{', '.join(group['anchor_ids'])}`",
        f"- Shared crop count: `{len(group['circuits'])}`",
        f"- Source book: {source.get('book', 'Unknown')}",
        f"- Source page: {source.get('page', 'Unknown')}",
        f"- Group folder: `{group['group_dir_local']}`",
        f"- Source crop path: `{group['original_paths']['source_crop_image']}`",
        "",
    ]

    lines.extend(
        build_image_table(
            [
                ("Source Page Image", group["shared_notebook_files"]["source_page_image"], 360),
                ("Source Crop Image", group["shared_notebook_files"]["source_crop_image"], 360),
            ]
        )
    )

    for circuit in group["circuits"]:
        lines.extend(
            [
                "",
                f"### {circuit['display_number']:02d}. {circuit['id']}",
                "",
                f"- Split: `{circuit['split']}`",
                f"- Included because it shares the same source crop: `{group['original_paths']['source_crop_image']}`",
                f"- Anchor member: `{str(circuit['is_anchor']).lower()}`",
                "",
            ]
        )
        lines.extend(
            build_image_table(
                [
                    ("Netlist Image", circuit["notebook_files"]["netlist_image"], 320),
                ]
            )
        )
        lines.extend(
            [
                "",
                "#### Metadata",
                "",
                "```json",
                json.dumps(circuit["metadata"], indent=2, ensure_ascii=False),
                "```",
                "",
                "- [ ] Metadata Correct",
                "- [ ] Metadata Incorrect",
                "",
                "#### Netlist",
                "",
                "```spice",
                circuit["netlist_text"].rstrip(),
                "```",
                "",
                "- [ ] Netlist Correct",
                "- [ ] Netlist Incorrect",
            ]
        )

    return "\n".join(lines)


def notebook_cell_markdown(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def ensure_safe_output_dir(output_dir: Path) -> None:
    if output_dir == ROOT:
        raise ValueError("Refusing to use the repository root as the output directory.")
    if ROOT not in output_dir.parents:
        raise ValueError("Refusing to delete an output directory outside the repository root.")


def build_notebook(
    groups: list[dict],
    notebook_path: Path,
    index_path: Path,
    seed: int,
    sample_size: int,
    generated_at_utc: str,
) -> None:
    total_circuits = sum(len(group["circuits"]) for group in groups)
    intro = "\n".join(
        [
            "# Further Manual Check",
            "",
            f"- Source index: `{relpath(index_path)}`",
            f"- Random seed: `{seed}`",
            f"- Requested anchor sample size: `{sample_size}`",
            f"- Output group count: `{len(groups)}`",
            f"- Output circuit count after shared-crop expansion: `{total_circuits}`",
            f"- Generated at UTC: `{generated_at_utc}`",
            "",
            "Each section starts from one sampled anchor circuit. If the same source crop image",
            "also appears in other netlist entries, all of those sibling circuits are merged into",
            "the same folder and the same notebook header.",
            "",
            "## Summary",
            "",
            build_summary_table(groups),
        ]
    )

    cells = [notebook_cell_markdown(intro)]
    cells.extend(notebook_cell_markdown(build_group_markdown(group)) for group in groups)

    notebook = {
        "cells": cells,
        "metadata": {
            "generated_at_utc": generated_at_utc,
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    notebook_path.write_text(json.dumps(notebook, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    index_path = args.index_path.resolve()
    output_dir = args.output_dir.resolve()
    samples_dir = output_dir / "samples"
    generated_at_utc = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    entries = load_index(index_path)
    anchor_groups = select_anchor_groups(entries, args.sample_size, args.seed)

    ensure_safe_output_dir(output_dir)
    if output_dir.exists():
        shutil.rmtree(output_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    manifest_groups: list[dict] = []
    for group in anchor_groups:
        anchor_id = group["anchor_ids"][0]
        group_dir = samples_dir / f"{group['display_numbers'][0]:02d}_{anchor_id}"
        group_dir.mkdir(parents=True, exist_ok=True)

        source_crop_original = (ROOT / group["source_image"]).resolve()
        source_page_original = resolve_source_page(source_crop_original) or source_crop_original

        source_crop_copied = group_dir / "shared_source_crop.png"
        source_page_copied = group_dir / "shared_source_page.png"
        copy_file(source_crop_original, source_crop_copied)
        copy_file(source_page_original, source_page_copied)

        circuit_manifest: list[dict] = []
        for entry in group["entries"]:
            circuit_id = entry["id"]
            copied_netlist_image = group_dir / f"{circuit_id}__netlist_image.png"
            copied_metadata = group_dir / f"{circuit_id}__metadata.json"
            copied_netlist = group_dir / f"{circuit_id}__netlist.cir"
            copied_entry = group_dir / f"{circuit_id}__index_entry.json"

            original_netlist_image = (ROOT / entry["image"]).resolve()
            original_metadata = (ROOT / entry["metadata"]).resolve()
            original_netlist = (ROOT / entry["netlist"]).resolve()

            copy_file(original_netlist_image, copied_netlist_image)
            copy_file(original_metadata, copied_metadata)
            copy_file(original_netlist, copied_netlist)
            copied_entry.write_text(json.dumps(entry, indent=2, ensure_ascii=False), encoding="utf-8")

            metadata = json.loads(copied_metadata.read_text(encoding="utf-8"))
            netlist_text = copied_netlist.read_text(encoding="utf-8")

            circuit_manifest.append(
                {
                    "display_number": entry["_display_number"],
                    "id": circuit_id,
                    "split": entry.get("split", ""),
                    "is_anchor": entry["_is_anchor"],
                    "original_paths": {
                        "image": entry["image"],
                        "netlist": entry["netlist"],
                        "metadata": entry["metadata"],
                        "source_crop_image": entry["source_image"],
                        "source_page_image": relpath(source_page_original),
                    },
                    "files": {
                        "netlist_image": relpath(copied_netlist_image),
                        "metadata": relpath(copied_metadata),
                        "netlist": relpath(copied_netlist),
                        "index_entry": relpath(copied_entry),
                    },
                    "notebook_files": {
                        "netlist_image": notebook_rel(copied_netlist_image, output_dir),
                        "metadata": notebook_rel(copied_metadata, output_dir),
                        "netlist": notebook_rel(copied_netlist, output_dir),
                        "index_entry": notebook_rel(copied_entry, output_dir),
                    },
                    "metadata": metadata,
                    "netlist_text": netlist_text,
                }
            )

        manifest_groups.append(
            {
                "group_index": group["group_index"],
                "display_numbers": group["display_numbers"],
                "display_label": group["display_label"],
                "anchor_numbers": group["anchor_numbers"],
                "anchor_ids": group["anchor_ids"],
                "group_dir": relpath(group_dir),
                "group_dir_local": notebook_rel(group_dir, output_dir),
                "original_paths": {
                    "source_crop_image": group["source_image"],
                    "source_page_image": relpath(source_page_original),
                },
                "shared_files": {
                    "source_crop_image": relpath(source_crop_copied),
                    "source_page_image": relpath(source_page_copied),
                },
                "shared_notebook_files": {
                    "source_crop_image": notebook_rel(source_crop_copied, output_dir),
                    "source_page_image": notebook_rel(source_page_copied, output_dir),
                },
                "circuits": circuit_manifest,
            }
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_groups, indent=2, ensure_ascii=False), encoding="utf-8")

    build_info = {
        "source_index": relpath(index_path),
        "seed": args.seed,
        "requested_anchor_sample_size": args.sample_size,
        "output_group_count": len(manifest_groups),
        "output_circuit_count": sum(len(group["circuits"]) for group in manifest_groups),
        "generated_at_utc": generated_at_utc,
        "output_dir": relpath(output_dir),
        "source_dataset_deleted": False,
    }
    (output_dir / "build_info.json").write_text(
        json.dumps(build_info, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    readme = "\n".join(
        [
            "# Further Manual Check",
            "",
            f"- Source index: `{relpath(index_path)}`",
            f"- Random seed: `{args.seed}`",
            f"- Requested anchor sample size: `{args.sample_size}`",
            f"- Output group count: `{len(manifest_groups)}`",
            f"- Output circuit count after shared-crop expansion: `{sum(len(group['circuits']) for group in manifest_groups)}`",
            f"- Generated at UTC: `{generated_at_utc}`",
            "",
            "## Structure",
            "",
            "- `samples/<NN>_<anchor_ckt_id>/`: one folder per sampled anchor group",
            "- Each group folder contains `shared_source_page.png` and `shared_source_crop.png` once",
            "- Each circuit in the group is stored in the same folder with files named `<ckt_id>__netlist_image.png`, `<ckt_id>__metadata.json`, `<ckt_id>__netlist.cir`, and `<ckt_id>__index_entry.json`",
            "- `manifest.json`: grouped manifest with all sibling circuits that share the same crop image",
            "- `build_info.json`: sampling and output counts",
            "- `further_manual_check.ipynb`: notebook grouped by shared source crop image",
            "- Original dataset files are only read and copied. The script deletes and recreates only the output folder you pass in.",
        ]
    )
    (output_dir / "README.md").write_text(readme + "\n", encoding="utf-8")

    notebook_path = output_dir / "further_manual_check.ipynb"
    build_notebook(
        manifest_groups,
        notebook_path,
        index_path,
        args.seed,
        args.sample_size,
        generated_at_utc,
    )


if __name__ == "__main__":
    main()
