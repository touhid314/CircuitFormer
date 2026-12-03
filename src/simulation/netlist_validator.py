"""
Topology validator for simple SPICE netlists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


_NODE_COUNTS = {
    'R': 2, 'C': 2, 'L': 2,
    'V': 2, 'I': 2,
    'D': 2, 'Q': 3, 'J': 3, 'B': 2,
    'M': 4,
    'T': 4, 'E': 4, 'G': 4, 'H': 4, 'W': 4,
    'X': None,   # variable: nodes ... subckt_name
    'K': 2, 'F': 2,
}

_GROUND_NAMES = {"0", "gnd"}


@dataclass
class TopologyValidation:
    ok: bool
    errors: List[str]
    warnings: List[str]


def validate_topology(netlist_text: str) -> TopologyValidation:
    """
    Validate whether a SPICE netlist has a minimal, simulatable topology.

    Rules checked:
      - At least one element line is present.
      - Each element has the required number of node tokens for its type.
      - A ground node exists (node "0" or "gnd").
      - No non-ground node appears only once (floating/single connection).
    Note: SPICE directives/commands (lines starting with '.') are ignored.
    """
    lines = _join_continuations(netlist_text)
    cleaned = _strip_non_elements(lines)

    if not cleaned:
        return TopologyValidation(False, ["No element lines found."], [])

    elements: List[Tuple[str, List[str]]] = []
    errors: List[str] = []
    warnings: List[str] = []

    for line in cleaned:
        tokens = line.split()
        if not tokens:
            continue
        name = tokens[0]
        if not _is_element_name(name):
            continue
        prefix = name[0].upper()

        nodes = _extract_nodes(prefix, tokens)
        if nodes is None:
            errors.append(f"{name}: insufficient tokens for element.")
            continue
        if any(not n for n in nodes):
            errors.append(f"{name}: empty node name.")
            continue

        elements.append((prefix, nodes))

    if not elements:
        return TopologyValidation(False, ["No valid elements parsed."], [])

    has_ground = any(_is_ground(n) for _, nodes in elements for n in nodes)
    if not has_ground:
        errors.append("No ground node found (expected node '0' or 'gnd').")

    # Basic connectivity check: nodes that appear only once are invalid.
    node_counts: Dict[str, int] = {}
    for _, nodes in elements:
        for node in nodes:
            node_counts[node] = node_counts.get(node, 0) + 1

    isolated = [n for n, cnt in node_counts.items() if cnt == 1 and not _is_ground(n)]
    if isolated:
        errors.append(f"Nodes with single connection: {', '.join(sorted(isolated))}.")

    ok = not errors
    return TopologyValidation(ok, errors, warnings)


def _extract_nodes(prefix: str, tokens: Sequence[str]) -> List[str] | None:
    if prefix in _NODE_COUNTS:
        count = _NODE_COUNTS[prefix]
        if count is None:
            # X: nodes ... subckt_name
            if len(tokens) < 3:
                return None
            return tokens[1:-1]
        if len(tokens) < 1 + count:
            return None
        return tokens[1:1 + count]
    # Fallback to 2 nodes for unknown prefixes
    if len(tokens) < 3:
        return None
    return tokens[1:3]


def _is_element_name(name: str) -> bool:
    if not name:
        return False
    if not name[0].isalpha():
        return False
    return True


def _is_ground(node: str) -> bool:
    return node.strip().lower() in _GROUND_NAMES


def _join_continuations(netlist_text: str) -> List[str]:
    lines: List[str] = []
    buf = ""
    for raw in netlist_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith('+'):
            buf += ' ' + line.lstrip()[1:].strip()
        else:
            if buf:
                lines.append(buf)
            buf = line
    if buf:
        lines.append(buf)
    return lines


def _strip_non_elements(lines: List[str]) -> List[str]:
    cleaned: List[str] = []
    element_prefixes = set("RCLVIDQJBMTEGHWKFX")
    in_control = False

    for idx, line in enumerate(lines):
        if idx == 0:
            # Always ignore the first line as the title line.
            continue
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith(".control"):
            in_control = True
            continue
        if s.lower().startswith(".endc"):
            in_control = False
            continue
        if in_control:
            continue
        if s.startswith('*') or s.startswith('.'):
            continue

        tokens = s.split()
        if not tokens:
            continue
        name = tokens[0]
        first_char = name[0].upper()
        is_element = _is_element_name(name) and first_char in element_prefixes

        if not is_element:
            continue

        s = s.split(';', 1)[0].rstrip()
        if s:
            cleaned.append(s)

    return cleaned


if __name__ == "__main__":
    import time

    netlist_path = "data/ckt_dataset/netlists/ckt_10019977.cir"

    with open(netlist_path, "r") as f:
        netlist_text = f.read()

    start = time.perf_counter()
    result = validate_topology(netlist_text)
    elapsed = time.perf_counter() - start
    print(result.ok)
    print(result.errors)
    print(result.warnings)
    print(f"validation_seconds={elapsed:.6f}")
