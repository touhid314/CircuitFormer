"""
Run ngspice on a directory of SPICE netlists with automatic repairs.

This module scans a directory for netlist files, injects missing model and
subcircuit placeholders (and an rshunt option) to bring simulability for topology only netlist, then
invokes ngspice in batch mode on each netlist in parallel. Results and
failures are summarized to stdout while detailed error logs are written to
`outputs/simulation_check/errors.log` and the failing netlist stems are
recorded in `outputs/simulation_check/errors_list.txt`.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Set, Tuple

# Import helpers are ordered to work in both package and script contexts.
try:
    from .ngspice_runner import NgspiceResult, run_ngspice
except ImportError:
    try:
        from src.simulation.ngspice_runner import NgspiceResult, run_ngspice
    except ImportError:  # pragma: no cover - last-resort fallback
        from ngspice_runner import NgspiceResult, run_ngspice


_DEFAULT_EXTS = (".cir", ".sp", ".spice", ".net")
_MODEL_DEFAULTS = {
    "D": "D(Is=1e-14)",
    "Q": "NPN(Is=1e-14 Bf=100)",
    "M": "NMOS(Level=1 Vto=1 Kp=1e-3)",
    "J": "NJF(Beta=1e-4 Vto=-2)",
    "S": "SW(Ron=1 Roff=1e9 Vt=0.5 Vh=0)",
    "Z": "NMF(Level=1)",
}


@dataclass
class SimulationFailure:
    netlist_path: str
    error: str
    returncode: int | None = None
    log_text: str = ""
    stderr: str = ""


def _find_netlists(netlist_dir: Path, extensions: Sequence[str]) -> List[Path]:
    exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
    paths: List[Path] = []
    for p in netlist_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            paths.append(p)
    return sorted(paths)


def _format_failure(failure: SimulationFailure) -> str:
    parts = [
        f"NETLIST: {failure.netlist_path}",
        f"ERROR: {failure.error}",
    ]
    if failure.returncode is not None:
        parts.append(f"RETURNCODE: {failure.returncode}")
    if failure.stderr:
        parts.append("STDERR:")
        parts.append(failure.stderr.rstrip())
    if failure.log_text:
        parts.append("NGSPICE LOG:")
        parts.append(failure.log_text.rstrip())
    return "\n".join(parts) + "\n"


def _join_continuations(netlist_text: str) -> List[str]:
    lines: List[str] = []
    buf = ""
    for raw in netlist_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("+"):
            buf += " " + line.lstrip()[1:].strip()
        else:
            if buf:
                lines.append(buf)
            buf = line
    if buf:
        lines.append(buf)
    return lines


def _extract_model_name(prefix: str, tokens: Sequence[str]) -> str | None:
    if prefix == "D" and len(tokens) >= 4:
        return tokens[3]
    if prefix == "Q":
        if len(tokens) >= 5:
            return tokens[4]
        return None
    if prefix == "M" and len(tokens) >= 6:
        return tokens[5]
    if prefix == "J" and len(tokens) >= 5:
        return tokens[4]
    if prefix == "S" and len(tokens) >= 6:
        return tokens[5]
    if prefix == "Z" and len(tokens) >= 5:
        return tokens[4]
    return None


def _strip_comments(line: str) -> str:
    # SPICE comments can start with ; or $ (and * for full line, handled elsewhere)
    if ";" in line:
        line = line.split(";", 1)[0]
    if "$" in line:
        line = line.split("$", 1)[0]
    return line.strip()


def _collect_model_defs(lines: List[str]) -> dict[str, str]:
    models: dict[str, str] = {}
    for line in lines:
        s = line.strip()
        if not s or s.startswith("*"):
            continue
        s = _strip_comments(s)
        if not s:
            continue
        if s.lower().startswith(".model"):
            tokens = s.split()
            if len(tokens) >= 3:
                mname = tokens[1].lower()
                # Type is usually the 3rd token. Handle cases like NPN(Is=...)
                mtype = tokens[2].split("(")[0].lower()
                models[mname] = mtype
    return models


def _collect_subckt_defs(lines: List[str]) -> Set[str]:
    subckts: Set[str] = set()
    for line in lines:
        s = line.strip()
        if not s or s.startswith("*"):
            continue
        s = _strip_comments(s)
        if not s:
            continue
        if s.lower().startswith(".subckt"):
            tokens = s.split()
            if len(tokens) >= 2:
                subckts.add(tokens[1].lower())
    return subckts


def _is_valid_model_name(name: str) -> bool:
    # Must start with a letter (or maybe underscore/%) and be alphanumeric.
    # Ngspice is lax, but purely numeric is definitely bad.
    # We'll valid strict start: alpha or _
    if not name:
        return False
    return name[0].isalpha() or name.startswith("_")


def _sanitize_model_name(name: str) -> str:
    if _is_valid_model_name(name):
        return name
    return f"M_{name}"


def _parse_bjt_model_token(tokens: List[str]) -> Tuple[str | None, int]:
    # Returns (model_name, token_index)
    # Q C B E [S] Model
    # tokens[0]=name, 1=C, 2=B, 3=E
    if len(tokens) < 5:
        return None, -1
    
    # Candidate 1: 4th token (index 4) - valid for 3-node
    t4 = tokens[4]
    idx4 = 4
    
    # If strictly 5 tokens, it MUST be index 4
    if len(tokens) == 5:
        return t4, idx4

    # If >= 6, it could be [S] Model
    # Check 5th token (index 5)
    t5 = tokens[5]
    idx5 = 5
    
    # If t5 is a parameter (contains =), then t4 is the model
    if "=" in t5:
        return t4, idx4
    
    # Heuristic:
    # If t4 looks like a node (numeric) and t5 looks like a model (alpha), pick t5
    # If t4 looks like a model (alpha), pick t4
    
    t4_is_alpha = t4[0].isalpha()
    t5_is_alpha = t5[0].isalpha()
    
    if t4_is_alpha:
        return t4, idx4
    
    if not t4_is_alpha and t5_is_alpha:
        # t4 is numeric (substrate node?), t5 is model
        return t5, idx5
        
    # Ambiguous or both numeric/both alpha. Default to t4 (3-node)
    # UNLESS t4 is numeric and t5 is numeric??
    # If we have `Q 1 2 3 4 5` -> unlikely valid without definitions.
    # Fallback to t4
    return t4, idx4


def _process_lines_and_collect_needs(
    lines: List[str], 
    existing_models: dict[str, str], 
    existing_subckts: Set[str]
) -> Tuple[List[str], List[Tuple[str, str]], List[Tuple[str, List[str]]]]:
    # Returns: (rewritten_lines, needed_models, needed_subckts)
    
    rewritten_lines: List[str] = []
    needed_models: List[Tuple[str, str]] = []
    needed_subckts: List[Tuple[str, List[str]]] = []
    seen_models: Set[str] = set()
    seen_subckts: Set[str] = set()

    for line in lines:
        s = line.strip()
        if not s or s.startswith("*") or s.startswith("."):
            rewritten_lines.append(line)
            continue
        
        # We process the line for device model extraction
        # We need to strip comments for parsing, but keep them in output?
        # Actually `line` contains the full text. `s` is stripped.
        # Let's work on `s_clean` for parsing. replacement will happen on `tokens`.
        
        comment_part = ""
        s_clean = s
        if ";" in s:
            parts = s.split(";", 1)
            s_clean = parts[0].strip()
            comment_part = " ;" + parts[1]
        elif "$" in s:
            parts = s.split("$", 1)
            s_clean = parts[0].strip()
            comment_part = " $" + parts[1]
            
        if not s_clean:
            rewritten_lines.append(line)
            continue
            
        tokens = s_clean.split()
        if not tokens:
            rewritten_lines.append(line)
            continue

        name = tokens[0]
        if not name or not name[0].isalpha():
            rewritten_lines.append(line)
            continue
            
        prefix = name[0].upper()
        
        # --- Handle Subcircuits (X) ---
        if prefix == "X":
            # Logic from before
            relevant_tokens = [t for t in tokens if "=" not in t]
            if len(relevant_tokens) >= 2:
                subckt_name = relevant_tokens[-1]
                
                # Logic to find where subckt_name is in original tokens
                subckt_token_idx = -1
                for i in range(len(tokens) - 1, -1, -1):
                    if tokens[i] == subckt_name:
                        subckt_token_idx = i
                        break
                
                if subckt_token_idx >= 1:
                    nodes = tokens[1:subckt_token_idx]  # nodes are between Xname and subcktName
                    
                    subckt_key = subckt_name.lower()
                    if subckt_key not in existing_subckts and subckt_key not in seen_subckts:
                        # Check validity? Subckt names can be anything? 
                        # Assuming they are valid for now.
                        needed_subckts.append((subckt_name, nodes))
                        seen_subckts.add(subckt_key)
            
            rewritten_lines.append(line) # X lines don't need rewriting usually
            continue


        # --- Handle Models (D, Q, M, J, S, Z) ---
        model_name = None
        token_idx = -1
        
        if prefix == "Q":
            model_name, token_idx = _parse_bjt_model_token(tokens)
        else:
            # Generic extraction for others
            extracted = _extract_model_name(prefix, tokens)
            if extracted:
                model_name = extracted
                # Find index (first occurrence after name?)
                # This is risky if model name is same as a node.
                # But typically model name is later.
                # Let's search from end or specific position?
                # _extract_model_name uses fixed indices often.
                # replicate logic to find idx
                if prefix == "D" and len(tokens) >= 4: token_idx = 3
                elif prefix == "M" and len(tokens) >= 6: token_idx = 5
                elif prefix == "J" and len(tokens) >= 5: token_idx = 4
                elif prefix == "S" and len(tokens) >= 6: token_idx = 5
                elif prefix == "Z" and len(tokens) >= 5: token_idx = 4
        
        if model_name and token_idx != -1 and token_idx < len(tokens):
            # Check validation / sanitization
            sanitized = _sanitize_model_name(model_name)
            
            needs_rewrite = (sanitized != model_name)
            
            model_key = sanitized.lower()
            
            # Check missing
            is_missing = False
            if model_key not in existing_models and model_key not in seen_models:
                if prefix in _MODEL_DEFAULTS:
                    is_missing = True
            elif model_key in existing_models:
                 # Check type mismatch (S vs SW)
                 mtype = existing_models[model_key]
                 if prefix == "S" and mtype != "sw":
                     is_missing = True

            if is_missing:
                needed_models.append((prefix, sanitized))
                seen_models.add(model_key)
            
            if needs_rewrite:
                tokens[token_idx] = sanitized
                # Reconstruct line. Preserve spacing? Hard.
                # Just join with spaces.
                new_line = " ".join(tokens) + comment_part
                rewritten_lines.append(new_line)
            else:
                rewritten_lines.append(line)
        else:
            rewritten_lines.append(line)

    return rewritten_lines, needed_models, needed_subckts


def _build_subckt_placeholders(
    missing: List[Tuple[str, List[str]]],
) -> List[str]:
    injected: List[str] = []
    for subckt_name, nodes in missing:
        # Create a dummy subcircuit logic:
        # .subckt NAME n1 n2 ...
        # R_dummy1 n1 0 1T
        # ...
        # .ends
        
        # We need generic names for the ports in the definition
        # But using the node names from the instantiation is fine because they are just placeholders
        # Wait, if we use the instantiation node names in the .subckt line, we are defining ports with those names.
        # Then inside we use those port names. This works.
        
        # However, to be cleaner, let's use numbering 1..N for ports
        port_names = [str(i) for i in range(1, len(nodes) + 1)]
        
        injected.append(f".subckt {subckt_name} {' '.join(port_names)}")
        injected.append(f"* Connect every pin to ground via a dummy resistor for {subckt_name}")
        for idx, port in enumerate(port_names, start=1):
            injected.append(f"R_dummy{idx} {port} 0 1T")
        injected.append(".ends")
    return injected


def _insert_injections(netlist_text: str, injected_lines: List[str]) -> str:
    if not injected_lines:
        return netlist_text
    out_lines: List[str] = []
    lines = netlist_text.splitlines()
    if lines:
        # Keep the title line (first line) intact
        out_lines.append(lines[0].rstrip("\n"))
        # Insert our injections after the title
        out_lines.extend(injected_lines)
        out_lines.append("") # spacer
        out_lines.extend(line.rstrip("\n") for line in lines[1:])
    else:
        out_lines.extend(injected_lines)
    return "\n".join(out_lines) + "\n"


def _get_model_definition(prefix: str, name: str) -> str:
    if prefix == "M":
        # Heuristic: if name implies PMOS, return PMOS model
        if "pmos" in name.lower():
            return "PMOS(Level=1 Vto=-1 Kp=1e-3)"
        return "NMOS(Level=1 Vto=1 Kp=1e-3)"
    return _MODEL_DEFAULTS.get(prefix, "")


def _inject_placeholders(netlist_text: str) -> str:
    lines = _join_continuations(netlist_text)
    if not lines:
        return netlist_text

    # Skip the first line (title line) for analysis
    # But we must include it in the final output!
    title_line = lines[0]
    analysis_lines = lines[1:]

    model_defs = _collect_model_defs(analysis_lines)
    subckt_defs = _collect_subckt_defs(analysis_lines)
    
    # Process lines: collect missing needs AND rewrite lines (sanitize)
    rewritten_body, needed_models, needed_subckts = _process_lines_and_collect_needs(
        analysis_lines, model_defs, subckt_defs
    )
    
    # Check if we need to add .options rshunt
    needs_rshunt = True
    for line in analysis_lines:
        if ".options" in line.lower() and "rshunt" in line.lower():
            needs_rshunt = False
            break

    injected: List[str] = []
    
    if needs_rshunt:
        injected.append(".options rshunt=1e12")
    
    for prefix, name in needed_models:
        definition = _get_model_definition(prefix, name)
        if definition:
            injected.append(f".model {name} {definition}")
    
    injected.extend(_build_subckt_placeholders(needed_subckts))
    
    # Reassemble: Title + Injected + Rewritten Body
    # Note: _insert_injections logic was: Title + Injected + Body
    # We can just construct it here.
    
    final_lines = [title_line]
    final_lines.extend(injected)
    if injected:
        final_lines.append("") # spacer
    final_lines.extend(rewritten_body)
    
    return "\n".join(final_lines) + "\n"


def _run_one(
    netlist_path: Path,
    ngspice_bin: str,
    output_root: Path,
) -> NgspiceResult | SimulationFailure:
    try:
        netlist_text = netlist_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as exc:
        return SimulationFailure(netlist_path=str(netlist_path), error=str(exc))

    # Pre-process the netlist to add placeholders
    try:
        netlist_text = _inject_placeholders(netlist_text)
    except Exception as exc:
        return SimulationFailure(netlist_path=str(netlist_path), error=f"Preprocessing failed: {str(exc)}")

    try:
        with tempfile.TemporaryDirectory(dir=str(output_root)) as temp_dir:
            return run_ngspice(
                netlist_text=netlist_text,
                ngspice_bin=ngspice_bin,
                work_dir=temp_dir,
                netlist_name=f"sim_{netlist_path.name}",
            )
    except Exception as exc:
        return SimulationFailure(netlist_path=str(netlist_path), error=str(exc))


def check_netlists(
    netlist_dir: str,
    ngspice_bin: str,
    output_dir: str = "outputs/simulation_check",
    log_path: str | None = None,
    extensions: Sequence[str] = _DEFAULT_EXTS,
    max_workers: int | None = None,
) -> List[SimulationFailure]:
    root_dir = Path(netlist_dir)
    if not root_dir.exists():
        raise FileNotFoundError(f"netlist directory not found: {root_dir}")

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    netlists = _find_netlists(root_dir, extensions)
    if not netlists:
        print("No netlists found.")
        return []
    total_count = len(netlists)

    workers = max_workers or max(1, (os.cpu_count() or 1))
    failures: List[SimulationFailure] = []
    ok_count = 0
    processed_count = 0

    if log_path is None:
        log_path = str(output_root / "errors.log")
    log_file = Path(log_path)
    # Ensure logs are empty at start
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_text("", encoding="utf-8")
    
    error_list_path = output_root / "errors_list.txt"
    error_list_path.write_text("", encoding="utf-8")

    print(f"Starting simulation of {total_count} netlists with {workers} workers...")
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(_run_one, p, ngspice_bin, output_root): p
            for p in netlists
        }
        try:
            for future in as_completed(future_map):
                result = future.result()
                original_path = future_map[future]
                processed_count += 1
                
                status_msg = ""
                is_error = False
                
                if isinstance(result, SimulationFailure):
                    is_error = True
                    failures.append(result)
                    status_msg = f"[ERROR] {result.error}"
                    
                    # Log full error details
                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(_format_failure(result))
                        f.write("-" * 80 + "\n\n")
                    
                    # Log just the filename
                    with error_list_path.open("a", encoding="utf-8") as f:
                        f.write(f"{original_path.stem}\n")

                elif not result.ok:
                    is_error = True
                    failure = SimulationFailure(
                        netlist_path=result.netlist_path,
                        error="ngspice simulation failed (check logs)",
                        returncode=result.returncode,
                        log_text=result.log_text,
                        stderr=result.stderr,
                    )
                    failures.append(failure)
                    status_msg = "[FAIL] ngspice returned non-zero or error in log"

                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(_format_failure(failure))
                        f.write("-" * 80 + "\n\n")

                    with error_list_path.open("a", encoding="utf-8") as f:
                        f.write(f"{original_path.stem}\n")

                else:
                    ok_count += 1
                    status_msg = "[OK]"

                # Print progress
                path_str = str(result.netlist_path) if hasattr(result, "netlist_path") else str(future_map[future])
                print(f"[{processed_count}/{total_count}] {status_msg} {path_str}")

        except KeyboardInterrupt:
            print("\nStopping...")
            executor.shutdown(wait=False, cancel_futures=True)
            raise

    print("-" * 40)
    print(f"Simulation Check Complete.")
    print(f"Total Netlists: {total_count}")
    print(f"Successful:     {ok_count}")
    print(f"Failures:       {len(failures)}")
    print(f"Error Log:      {log_path}")
    print(f"Error List:     {error_list_path}")
    return failures


def _parse_extensions(raw: str | None) -> Iterable[str]:
    if not raw:
        return _DEFAULT_EXTS
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    return parts or _DEFAULT_EXTS


def main() -> int:
    parser = argparse.ArgumentParser(description="Run robust ngspice simulations on netlists.")
    parser.add_argument(
        "netlist_dir",
        nargs="?",
        default="data/ckt_dataset/netlists",
        help="Directory containing netlists.",
    )
    parser.add_argument(
        "ngspice_bin",
        nargs="?",
        default="tools/ngspice-43_64/bin",
        help="Directory containing ngspice.exe; falls back to ngspice on PATH.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/simulation_check",
        help="Directory to store per-netlist outputs and logs.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of worker threads (default: CPU count).",
    )
    args = parser.parse_args()

    try:
        check_netlists(
            netlist_dir=args.netlist_dir,
            ngspice_bin=args.ngspice_bin,
            output_dir=args.output_dir,
            max_workers=args.workers,
        )
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
