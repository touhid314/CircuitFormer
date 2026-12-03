"""
Simple ngspice runner for batch simulations.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class NgspiceResult:
    ok: bool
    returncode: int
    log_text: str
    stdout: str
    stderr: str
    netlist_path: str
    log_path: str
    raw_path: str


def find_ngspice(ngspice_bin: str) -> Path:
    """Return the ngspice executable in ngspice_bin, else the one on PATH."""
    # ngspice.exe is only usable on Windows; elsewhere look for a native binary.
    exe_path = Path(ngspice_bin) / ("ngspice.exe" if os.name == "nt" else "ngspice")
    if exe_path.exists():
        return exe_path
    on_path = shutil.which("ngspice")
    if on_path is None:
        raise FileNotFoundError(f"ngspice executable not found in {ngspice_bin} or on PATH")
    return Path(on_path)


def ngspice_version(exe_path: Path) -> str:
    """Return e.g. 'ngspice-42', or 'ngspice (unknown version)'."""
    try:
        out = subprocess.run([str(exe_path), "-v"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    for line in out.splitlines():
        if "ngspice-" in line:
            return line.strip("* ").split(":")[0].strip()
    return "ngspice (unknown version)"


def run_ngspice(
    netlist_text: str,
    ngspice_bin: str,
    work_dir: Optional[str] = None,
    netlist_name: str = "input.cir",
) -> NgspiceResult:
    """
    Run ngspice in batch mode and return the simulation result.

    Args:
        netlist_text: Full netlist text to simulate.
        ngspice_bin: Directory containing ngspice.exe (Windows) or ngspice.
            If neither is there, ngspice on PATH is used (e.g. /usr/bin/ngspice).
        work_dir: Output directory for temp files (defaults to ./outputs/ngspice).
        netlist_name: Filename for the netlist.
    """
    exe_path = find_ngspice(ngspice_bin)

    out_dir = Path(work_dir) if work_dir else Path("outputs") / "ngspice"
    out_dir.mkdir(parents=True, exist_ok=True)

    netlist_path = out_dir / netlist_name
    log_path = out_dir / "ngspice.log"
    raw_path = out_dir / "ngspice.raw"

    netlist_path.write_text(netlist_text, encoding="utf-8")

    cmd = [
        str(exe_path),
        "-b",
        "-o",
        str(log_path),
        "-r",
        str(raw_path),
        str(netlist_path),
    ]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    log_text = ""
    if log_path.exists():
        log_text = log_path.read_text(encoding="utf-8", errors="ignore")

    ok = proc.returncode == 0 and "error" not in log_text.lower()

    return NgspiceResult(
        ok=ok,
        returncode=proc.returncode,
        log_text=log_text,
        stdout=proc.stdout,
        stderr=proc.stderr,
        netlist_path=str(netlist_path),
        log_path=str(log_path),
        raw_path=str(raw_path),
    )


def test_run() -> None:
    netlist_path = "data/ckt_dataset/netlists/ckt_10019977.cir"
    netlist_text = Path(netlist_path).read_text(encoding="utf-8")

    result = run_ngspice(
        netlist_text=netlist_text,
        ngspice_bin="tools/ngspice-43_64/bin",
        work_dir="outputs/ngspice",
        netlist_name=Path(netlist_path).name,
    )

    print("ok:", result.ok)
    print("returncode:", result.returncode)
    print("log path:", result.log_path)
    print("raw path:", result.raw_path)
    if result.log_text:
        print("log (first 20 lines):")
        print("\n".join(result.log_text.splitlines()[:20]))
    if result.stderr:
        print("stderr:")
        print(result.stderr)


if __name__ == "__main__":
    test_run()
