"""
Evaluate predicted netlists for basic ngspice validity.

Given an eval file that includes sections with a "Predicted Netlist:" block,
this script extracts each predicted netlist, runs it through the same
placeholder-injection logic as `src.simulation.simulation_check`, and then simulates it
with ngspice. The outcome (ok / no) is written to a companion
`<input>_validity.txt` file.

example usage:
python -m src.evaluation.eval_validity outputs/experiment_bpe3/<eval_file>.txt --ngspice-bin tools/ngspice-43_64/bin

"""

from __future__ import annotations

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

try:
    # Preferred: package-relative when run as `python -m src.eval_validity`
    from src.simulation.ngspice_runner import NgspiceResult, find_ngspice, ngspice_version, run_ngspice
    from src.simulation.simulation_check import _inject_placeholders
except ImportError:
    try:
        # Fallback for environments using the `src` package name explicitly
        from src.simulation.ngspice_runner import NgspiceResult, find_ngspice, ngspice_version, run_ngspice
        from src.simulation.simulation_check import _inject_placeholders
    except ImportError:  # pragma: no cover - last resort for script-style invocation
        from ngspice_runner import NgspiceResult, find_ngspice, ngspice_version, run_ngspice
        from simulation_check import _inject_placeholders


@dataclass
class PredictedNetlist:
    circuit_id: str
    lines: List[str]


def _parse_sections(text: str) -> List[str]:
    # Sections are delimited by a line of "=" characters in the provided files.
    raw_sections = text.split("============================================================")
    return [s.strip() for s in raw_sections if s.strip()]


def _extract_predicted_netlist(section: str) -> Tuple[str | None, List[str]]:
    circuit_id: str | None = None
    predicted: List[str] = []
    in_predicted = False

    for raw_line in section.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        lower = line.lower()
        if lower.startswith("circuit id"):
            # "Circuit ID: 1" -> "1"
            parts = line.split(":", 1)
            if len(parts) == 2:
                circuit_id = parts[1].strip()
            continue

        if lower.startswith("predicted netlist"):
            in_predicted = True
            predicted = []
            continue

        if lower.startswith("ground truth"):
            in_predicted = False
            continue

        if in_predicted:
            predicted.append(raw_line.rstrip("\n"))

    return circuit_id, predicted


def _parse_eval_file(path: Path) -> List[PredictedNetlist]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections = _parse_sections(text)
    items: List[PredictedNetlist] = []

    for section in sections:
        circuit_id, predicted = _extract_predicted_netlist(section)
        if circuit_id is None or not predicted:
            continue
        items.append(PredictedNetlist(circuit_id=circuit_id, lines=predicted))

    return items


def _ensure_end(lines: Iterable[str]) -> List[str]:
    normalized = [l.rstrip() for l in lines if l.strip()]
    has_end = any(l.strip().lower().startswith(".end") for l in normalized)
    if not has_end:
        normalized.append(".end")
    return normalized


_MODEL_NAME_REPLACEMENTS = {
    "D": "D",
    "Q": "NPN",
    "M": "NMOS",
    "J": "NJF",
    "S": "SW",
    "Z": "NMF",
}


def _replace_model_placeholders(lines: Iterable[str]) -> List[str]:
    updated: List[str] = []
    for raw_line in lines:
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("*") or line.lstrip().startswith("."):
            updated.append(line)
            continue

        tokens = line.split()
        if not tokens:
            updated.append(line)
            continue

        name = tokens[0]
        if not name or not name[0].isalpha():
            updated.append(line)
            continue

        prefix = name[0].upper()
        replacement = _MODEL_NAME_REPLACEMENTS.get(prefix)
        if not replacement and prefix != "T":
            updated.append(line)
            continue

        # Replace trailing "model" placeholder if present.
        if replacement and tokens[-1].lower() == "model":
            tokens[-1] = replacement
            updated.append(" ".join(tokens))
            continue

        if prefix == "T":
            tokens_lower = [t.lower() for t in tokens]
            has_z0 = any(t.startswith("z0=") for t in tokens_lower)
            has_td = any(t.startswith("td=") for t in tokens_lower)
            if not has_z0:
                tokens.append("Z0=50")
            if not has_td:
                tokens.append("TD=1ns")
            updated.append(" ".join(tokens))
            continue

        updated.append(line)

    return updated


def _build_netlist_text(circuit: PredictedNetlist) -> str:
    body = _replace_model_placeholders(circuit.lines)
    body = _ensure_end(body)
    assembled = [f"Circuit {circuit.circuit_id}"]
    assembled.extend(body)
    return "\n".join(assembled) + "\n"


def _simulate_netlist(
    circuit: PredictedNetlist,
    ngspice_bin: str,
    work_root: Path,
) -> NgspiceResult:
    netlist_text = _build_netlist_text(circuit)
    injected = _inject_placeholders(netlist_text)

    with tempfile.TemporaryDirectory(dir=work_root) as tmpdir:
        return run_ngspice(
            netlist_text=injected,
            ngspice_bin=ngspice_bin,
            work_dir=tmpdir,
            netlist_name=f"ckt_{circuit.circuit_id}.cir",
        )


def _summarize_failure(result: NgspiceResult) -> str:
    if result.stderr:
        return result.stderr.strip().splitlines()[0]
    if result.log_text:
        for line in result.log_text.splitlines():
            if "error" in line.lower():
                return line.strip()
    return f"ngspice returncode {result.returncode}"


def evaluate_file(
    input_path: Path,
    ngspice_bin: str,
    output_dir: Path | None = None,
) -> Path:
    circuits = _parse_eval_file(input_path)
    if not circuits:
        raise ValueError(f"No predicted netlists found in {input_path}")

    out_path = input_path.with_name(f"{input_path.stem}_validity.txt")
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / out_path.name

    out_path.parent.mkdir(parents=True, exist_ok=True)

    results: List[str] = []
    failures: List[str] = []
    work_root = out_path.parent
    ok_count = 0

    for circuit in circuits:
        try:
            result = _simulate_netlist(circuit, ngspice_bin, work_root)
            status = "ok" if result.ok else "no"
        except Exception as exc:
            status = "no"
            failure_line = f"{circuit.circuit_id}\t{status}\t{exc}"
            results.append(failure_line)
            failures.append(failure_line)
            print("=" * 80)
            print(f"[Circuit {circuit.circuit_id}] Simulation exception")
            print("-" * 80)
            print(str(exc))
            print("=" * 80)
            continue
        if status == "ok":
            ok_count += 1
        if status != "ok":
            message = _summarize_failure(result)
            line = f"{circuit.circuit_id}\t{status}\t{message}"
            print("=" * 80)
            print(f"[Circuit {circuit.circuit_id}] ngspice failure")
            print("-" * 80)
            if result.stderr:
                print(result.stderr.rstrip())
            if result.log_text:
                print(result.log_text.rstrip())
            print("=" * 80)
        else:
            line = f"{circuit.circuit_id}\t{status}"
        results.append(line)
        if status != "ok":
            failures.append(line)

    total = len(circuits)
    pct_ok = (ok_count / total * 100.0) if total else 0.0
    exe = find_ngspice(ngspice_bin)
    header_lines = [
        f"Simulated using {ngspice_version(exe)} ({exe})",
        f"Simulated without error: {ok_count}/{total} ({pct_ok:.2f}%)",
        "",
    ]
    failure_section = []
    if failures:
        failure_section = [
            "",
            "Failed netlists:",
            *failures,
        ]
    out_path.write_text("\n".join(header_lines + results + failure_section) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run predicted netlists from an eval file through ngspice to check validity.",
    )
    parser.add_argument(
        "input_file",
        help="Path to the eval file containing Predicted Netlist sections.",
    )
    parser.add_argument(
        "--ngspice-bin",
        default="tools/ngspice-43_64/bin",
        help="Directory containing ngspice.exe (default: tools/ngspice-43_64/bin); falls back to ngspice on PATH.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional directory for the validity output file (defaults to alongside the input file).",
    )
    args = parser.parse_args()

    input_path = Path(args.input_file)
    output_dir = Path(args.output_dir) if args.output_dir else None

    try:
        out_path = evaluate_file(
            input_path=input_path,
            ngspice_bin=args.ngspice_bin,
            output_dir=output_dir,
        )
        print(f"Wrote validity results to {out_path}")
    except Exception as exc:
        print(f"Error: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
