"""
Circuit netlist normalizer for the CKT Tokenizer 
2025, Touhidul Islam
University of Florida
----

Topology-only normalizer with explicit rules:
- Drop comments/directives and treat the first non-comment line as a title (skip it).
- Join continuation lines starting with "+".
- Strip instance names for most elements; keep only the device prefix (R/C/L/V/…).
- Renumber nodes to integers starting at 0 (ground detected by name -> 0; others in order of appearance; reserve 1+ if ground exists).
- For branch-identified elements (V for F/H, L for K), insert a dummy 0 V element to form a 3-node branch:
  * Each V becomes: VD n1 ndummy + V ndummy n2. The branch is (n1, ndummy, n2).
  * Each L becomes: LD n1 ndummy + L ndummy n2. The branch is (n1, ndummy, n2).
- Emit F/H as: F/H <out+> <out-> <ctrl_n1> <ctrl_dummy> <ctrl_n2> (no gain kept).
- Emit K as: K <L1_n1> <L1_dummy> <L1_n2> <L2_n1> <L2_dummy> <L2_n2> (no k kept).
- Add 0 V ties to ground for any connected component with no ground node (to avoid floating loops).
- All values are stripped, including 0V Vsense source values.
- Reconstruction re-names instances sequentially per prefix, keeps VD/LD explicitly, restores F/H/K connectivity, and assigns placeholder value 1 to make the output SPICE-runnable (topology preserved as normalized).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


GROUND_NAMES = {"0", "gnd"}
ELEMENT_PREFIXES = set("RCLVIDQJBMTEGHWKFXAPONSUYZ")
NODE_COUNTS = {
    "R": 2,
    "C": 2,
    "L": 2,
    "LD": 2,
    "V": 2,
    "VD": 2,
    "I": 2,
    "D": 2,
    "Q": 3,
    "J": 3,
    "B": 2,
    "M": 4,
    "T": 4,
    "O": 4,
    "Y": 4,
    "P": 4,
    "E": 4,
    "G": 4,
    "H": 4,
    "W": 4,
    "S": 4,
    "X": None,
    "A": None,
    "N": None,
    "U": 3,
    "Z": 3,
    "K": 2,
    "F": 2,
}


def join_continuations(text: str) -> List[str]:
    lines: List[str] = []
    buf = ""
    for raw in text.splitlines():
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


def strip_non_elements(lines: List[str]) -> List[str]:
    cleaned: List[str] = []
    in_subckt = False

    for i, line in enumerate(lines):
        s = line.strip()
        if not s:
            continue
        
        # In SPICE, the very first line is the title.
        # We skip it unconditionally.
        if i == 0:
            continue
            
        # Ignore subcircuit definitions (we only process top-level topology)
        lower_s = s.lower()
        if lower_s.startswith(".subckt"):
            in_subckt = True
            continue
        if lower_s.startswith(".ends"):
            in_subckt = False
            continue
        
        if in_subckt:
            continue

        if s.startswith("*") or s.startswith("."):
            continue

        first_tok = s.split()[0]
        first_char = first_tok[0].upper()
        # is_element = first_char.isalpha() and first_char in ELEMENT_PREFIXES
        
        # Additional check if needed, but usually we just keep non-comments
        s = s.split(";", 1)[0].rstrip()
        if s:
            cleaned.append(s)
    return cleaned


def extract_nodes(tokens: Sequence[str]) -> List[str]:
    name = tokens[0]
    prefix = name[0].upper()
    if prefix in NODE_COUNTS:
        count = NODE_COUNTS[prefix]
        if count is None:
            if len(tokens) >= 3:
                return tokens[1:-1]
            return tokens[1:]
        return tokens[1 : 1 + count]
    return tokens[1:3]


class Normalizer:
    def __init__(self) -> None:
        self.node_map: Dict[str, str] = {}
        self.next_node = 0
        # Map original element name -> branch triple (n1, dummy, n2)
        self.voltage_branches: Dict[str, Tuple[str, str, str]] = {}
        self.inductor_branches: Dict[str, Tuple[str, str, str]] = {}

    def normalize(self, netlist: str) -> str:
        lines = strip_non_elements(join_continuations(netlist))
        self._prime_ground(lines)
        entries: List[Dict[str, object]] = []
        self.voltage_branches.clear()
        self.inductor_branches.clear()

        # Pre-pass: Identify V and L names that are referenced by F/H or K elements.
        referenced_v: set[str] = set()
        referenced_l: set[str] = set()

        for line in lines:
            tokens = line.split()
            if not tokens:
                continue
            name = tokens[0]
            prefix = name[0].upper()
            
            if prefix in ("F", "H", "W"):
                # Syntax: Fname N+ N- Vcontrolling Gain
                # Vcontrolling is index 3
                if len(tokens) >= 4:
                    referenced_v.add(tokens[3])
            elif prefix == "K":
                # Syntax: Kname L1 L2 Coupling
                if len(tokens) > 1: referenced_l.add(tokens[1])
                if len(tokens) > 2: referenced_l.add(tokens[2])

        # Pass 1: assign node IDs, rename elements, record V/L nodes.
        for line in lines:
            tokens = line.split()
            if not tokens:
                continue
            name = tokens[0]
            prefix = name[0].upper()

            if prefix in ("F", "H", "W"):
                main_nodes = [self._node_id(t) for t in tokens[1:3]]
                ctrl_name = tokens[3] if len(tokens) >= 4 else ""
                gain_tokens = tokens[4:]
                entries.append(
                    {
                        "type": prefix,
                        "name": prefix,
                        "nodes": main_nodes,
                        "ctrl": ctrl_name,
                        "gain": gain_tokens,
                    }
                )
            elif prefix == "K":
                l1 = tokens[1] if len(tokens) > 1 else ""
                l2 = tokens[2] if len(tokens) > 2 else ""
                kval = tokens[3:] if len(tokens) > 3 else []
                entries.append(
                    {"type": "K", "name": prefix, "l1": l1, "l2": l2, "kval": kval}
                )
            elif prefix == "V":
                nodes = [self._node_id(n) for n in extract_nodes(tokens)]
                # Split only if this specific voltage source is referenced
                if name in referenced_v and len(nodes) >= 2:
                    dummy = self._new_dummy_node()
                    self.voltage_branches[name] = (nodes[0], dummy, nodes[1])
                    # Insert dummy sensor then the actual source
                    entries.append({"type": "VD", "name": "VD", "nodes": [nodes[0], dummy]})
                    entries.append({"type": "V", "name": "V", "nodes": [dummy, nodes[1]]})
                else:
                    entries.append({"type": prefix, "name": prefix, "nodes": nodes})
            elif prefix == "L":
                nodes = [self._node_id(n) for n in extract_nodes(tokens)]
                # Split only if this specific inductor is referenced
                if name in referenced_l and len(nodes) >= 2:
                    dummy = self._new_dummy_node()
                    self.inductor_branches[name] = (nodes[0], dummy, nodes[1])
                    entries.append({"type": "LD", "name": "LD", "nodes": [nodes[0], dummy]})
                    entries.append({"type": "L", "name": "L", "nodes": [dummy, nodes[1]]})
                else:
                    entries.append({"type": prefix, "name": prefix, "nodes": nodes})
            else:
                nodes = [self._node_id(n) for n in extract_nodes(tokens)]
                entries.append({"type": prefix, "name": prefix, "nodes": nodes})

        # Pass 2: emit normalized lines with special handling.
        out: List[str] = []
        for entry in entries:
            etype = entry["type"]  # type: ignore[index]
            if etype in ("F", "H", "W"):
                out.extend(
                    self._handle_controlled_source(
                        entry["name"],  # type: ignore[arg-type]
                        entry["nodes"],  # type: ignore[arg-type]
                        entry["ctrl"],  # type: ignore[arg-type]
                        entry["gain"],  # type: ignore[arg-type]
                    )
                )
            elif etype == "K":
                out.extend(
                    self._handle_coupling(
                        entry["name"],  # type: ignore[arg-type]
                        entry["l1"],  # type: ignore[arg-type]
                        entry["l2"],  # type: ignore[arg-type]
                        entry["kval"],  # type: ignore[arg-type]
                    )
                )
            else:
                out.append(self._fmt_line(entry["name"], entry["nodes"]))  # type: ignore[arg-type]

        out.extend(self._tie_floating_components(out))
        return "\n".join(out)

    def _prime_ground(self, lines: List[str]) -> None:
        # Reserve node 0 if any ground is present.
        has_ground = any(
            any(n.strip().lower() in GROUND_NAMES for n in extract_nodes(line.split()))
            for line in lines
        )
        self.next_node = 1 if has_ground else 0

    def _node_id(self, token: str) -> str:
        if token.strip().lower() in GROUND_NAMES:
            return "0"
        clean = re.sub(r"[+,]", "", token)
        if clean not in self.node_map:
            self.node_map[clean] = str(self.next_node)
            self.next_node += 1
        return self.node_map[clean]

    def _new_dummy_node(self) -> str:
        node = str(self.next_node)
        self.next_node += 1
        return node

    def _fmt_line(self, name: str, nodes: List[str], tail: str = "") -> str:
        line = name
        if nodes:
            line += " " + " ".join(nodes)
        if tail:
            line += " " + tail
        return line

    def _handle_controlled_source(
        self, name: str, nodes: List[str], ctrl_name: str, gain_tokens: List[str]
    ) -> List[str]:
        ctrl = self.voltage_branches.get(ctrl_name, ("?", "?", "?"))
        branch_nodes = [ctrl[0], ctrl[1], ctrl[2]]
        # Drop gain in normalized form; keep only connectivity.
        return [self._fmt_line(name, nodes + branch_nodes)]

    def _handle_coupling(self, name: str, l1: str, l2: str, kval: List[str]) -> List[str]:
        nodes1 = self.inductor_branches.get(l1, ("?", "?", "?"))
        nodes2 = self.inductor_branches.get(l2, ("?", "?", "?"))
        # Drop coupling value in normalized form.
        line = f"{name} {nodes1[0]} {nodes1[1]} {nodes1[2]} {nodes2[0]} {nodes2[1]} {nodes2[2]}"
        return [line]

    def _tie_floating_components(self, lines: List[str]) -> List[str]:
        """
        Ensure every connected component has a path to ground by adding 0V sources
        from one node of each floating component to node 0.
        """
        adj: Dict[str, List[str]] = {}

        def add_edge(a: str, b: str) -> None:
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

        def conduction_nodes(parts: List[str]) -> List[str]:
            """
            Return only the nodes that are electrically connected (ignore control
            references such as F/H/E/G control terminals, and skip K entirely).
            """
            if not parts:
                return []
            prefix = parts[0][0].upper()
            # K has no conductive nodes; F/H/E/G only connect at their first two.
            if prefix == "K":
                return []
            if prefix in {"F", "H", "E", "G", "B"}:
                return parts[1:3]
            # Default: use the declared node count if available, otherwise all.
            count = NODE_COUNTS.get(prefix)
            if count is None:
                return parts[1:]
            return parts[1 : 1 + count]

        numeric = re.compile(r"^-?\d+$")
        for line in lines:
            parts = line.split()
            nodes = [p for p in conduction_nodes(parts) if numeric.match(p)]
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    add_edge(nodes[i], nodes[j])

        seen: set[str] = set()
        ties: List[str] = []

        for node in list(adj.keys()):
            if node in seen:
                continue
            stack = [node]
            component: set[str] = set()
            has_ground = False
            while stack:
                n = stack.pop()
                if n in seen:
                    continue
                seen.add(n)
                component.add(n)
                if n == "0":
                    has_ground = True
                for nb in adj.get(n, []):
                    if nb not in seen:
                        stack.append(nb)
            if component and not has_ground:
                anchor = sorted(component, key=lambda x: int(x))[0]
                ties.append(self._fmt_line("V", [anchor, "0"], "0"))

        return ties


def reconstruct(norm_text: str, clean: bool = False) -> str:
    """
    Recreate a SPICE-like netlist from normalized text.
    Handles merging of VD/V and LD/L pairs back into original components
    and resolves F/H/K/W references to component names.
    """
    lines = [l.strip() for l in norm_text.splitlines() if l.strip()]
    
    # 1. Parse all components
    components = []
    counts: Dict[str, int] = {}
    
    # Helper to generate Name
    def gen_name(prefix):
        counts[prefix] = counts.get(prefix, 0) + 1
        if clean: return prefix 
        return f"{prefix}{counts[prefix]}"

    # Pass 0: Initial parse and naming
    for line in lines:
        parts = line.split()
        if not parts: continue
        prefix = parts[0].upper()
        nodes = parts[1:]
        
        # Auto-name everything initially
        name = gen_name(prefix)
        
        comp = {
            "prefix": prefix,
            "nodes": nodes,
            "name": name,
            "merged": False # Will be marked True if merged into another
        }
        components.append(comp)

    # 2. Merge Logic (VD+V -> V, LD+L -> L)
    # Map (n1, n2) -> Component
    vd_map = {} # (n1, dummy) -> comp
    ld_map = {} # (n1, dummy) -> comp
    v_map_by_node = {} # dummy -> comp (V connected to dummy)
    l_map_by_node = {} # dummy -> comp (L connected to dummy)

    for c in components:
        if c['prefix'] == 'VD' and len(c['nodes']) == 2:
            vd_map[tuple(c['nodes'])] = c
        elif c['prefix'] == 'LD' and len(c['nodes']) == 2:
            ld_map[tuple(c['nodes'])] = c
        elif c['prefix'] == 'V' and len(c['nodes']) == 2:
             v_map_by_node[c['nodes'][0]] = c
        elif c['prefix'] == 'L' and len(c['nodes']) == 2:
             l_map_by_node[c['nodes'][0]] = c

    merged_map = {} # old_name -> new_name
    
    for vd_nodes, vd_comp in vd_map.items():
        dummy = vd_nodes[1]
        if dummy in v_map_by_node:
            v_comp = v_map_by_node[dummy]
            vd_comp['merged'] = True
            v_comp['nodes'] = [vd_nodes[0], v_comp['nodes'][1]]
            merged_map[vd_comp['name']] = v_comp['name']
            merged_map[v_comp['name']] = v_comp['name']

    for ld_nodes, ld_comp in ld_map.items():
        dummy = ld_nodes[1]
        if dummy in l_map_by_node:
            l_comp = l_map_by_node[dummy]
            ld_comp['merged'] = True
            l_comp['nodes'] = [ld_nodes[0], l_comp['nodes'][1]]
            merged_map[ld_comp['name']] = l_comp['name']
            merged_map[l_comp['name']] = l_comp['name']

    # 3. Output Generation
    final_lines = []
    
    for c in components:
        if c['merged']:
            continue
            
        prefix = c['prefix']
        nodes = c['nodes']
        name = c['name']
        
        value_suffix = [] if clean else ["1"]
        
        # Active devices use "model" placeholder
        if not clean and prefix in ('M', 'Q', 'D', 'J', 'Z', 'S', 'W', 'X'):
             value_suffix = ["model"]
        
        # References (F, H)
        if prefix in ('F', 'H', 'W'):
             if len(nodes) >= 5:
                 port_nodes = nodes[:-3]
                 ctrl_triple = nodes[-3:]
                 vd_key = (ctrl_triple[0], ctrl_triple[1])
                 if vd_key in vd_map:
                     vd_c = vd_map[vd_key]
                     ref_name = merged_map.get(vd_c['name'], vd_c['name'])
                     final_lines.append(f"{name} {' '.join(port_nodes)} {ref_name} {' '.join(value_suffix)}")
                     continue
        


        # Coupling (K)
        if prefix == 'K':
             if len(nodes) >= 6:
                 # Normalized as: l1_n1 l1_dummy l1_n2 ...
                 l1_triple = nodes[:3]
                 l2_triple = nodes[3:6]
                 
                 # Resolve L1
                 ld1_key = (l1_triple[0], l1_triple[1])
                 l1_name = "L?"
                 if ld1_key in ld_map:
                     l1_c = ld_map[ld1_key]
                     l1_name = merged_map.get(l1_c['name'], l1_c['name'])
                     
                 # Resolve L2
                 ld2_key = (l2_triple[0], l2_triple[1])
                 l2_name = "L?"
                 if ld2_key in ld_map:
                     l2_c = ld_map[ld2_key]
                     l2_name = merged_map.get(l2_c['name'], l2_c['name'])

                 final_lines.append(f"{name} {l1_name} {l2_name} {' '.join(value_suffix)}")
                 continue

        final_lines.append(f"{name} {' '.join(nodes)} {' '.join(value_suffix)}")

    return "\n".join(final_lines)


def demo() -> None:
    text = """Example Circuit utilizing K (Mutual Inductance), F (CCCS), and H (CCVS)
* ------------------------------------------------------------------------

* --- 1. THE CONTROLLING CURRENT (SENSING CIRCUIT) ---
* We generate a 1kHz Sine wave. We place a 0V source named 'Vsense'
* in series to act as an ammeter. F and H will read the current flowing here.
Vmain 1 0 SIN(0 1 1k)
Rlimit 1 2 1k
Vsense 2 0 0     ; This is the 0V dummy source measuring I(Vsense)

* --- 2. THE F ELEMENT (Current-Controlled Current Source) ---
* Syntax: Fname N+ N- Vcontrolling Gain
* Logic: Mirror the current from Vsense with a gain of 2x.
F1 3 0 Vsense 2.0 

* Load resistor for F1 to verify the current
* V(3) should be: I(Vsense) * Gain(2) * Rload(1k)
R_F_load 3 0 1k

* --- 3. THE H ELEMENT (Current-Controlled Voltage Source) ---
* Syntax: Hname N+ N- Vcontrolling Transresistance
* Logic: Generate voltage equal to I(Vsense) * 2000 Ohms
H1 4 0 Vsense 2000

* Load resistor for H1 (H1 is a voltage source, so it drives this node directly)
R_H_load 4 0 10k

* --- 4. THE K ELEMENT (Mutual Inductance / Transformer) ---
* Syntax: Kname Inductor1 Inductor2 CouplingCoefficient
* Logic: A 1:1 Transformer with perfect coupling (k=1)

* Primary Side
Vtrans 5 0 SIN(0 5 1k)
Rpri 5 6 10
Lpri 6 0 1m

* Secondary Side
Lsec 7 0 1m
Rsec_load 7 0 1k

* The Coupling definition
K1 Lpri Lsec 1.0

* --- SIMULATION COMMANDS ---
.tran 10u 5m
.end
"""

#     text = """RLC Circuit Transient Analysis
# I1 0 1 3
# R1 1 0 10
# S1 1 2 4 0 SMOD
# C1 2 0 4
# L1 2 3 1
# R2 3 0 5
# I2 0 3 PWL(0 0 1n 4)
# * Node 0: ground
# * Node 1: junction of 3A source, 10 ohm resistor, and switch
# * Node 2: junction of switch, 4F capacitor, and 1H inductor (node for voltage v)
# * Node 3: junction of 1H inductor, 5 ohm resistor, and 4u(t) source
# * Node 4: control node for switch S1 (opens at t=0)
# """

    norm = Normalizer().normalize(text)
    denorm = reconstruct(norm)
    print("=== Raw ===")
    print(text.strip())
    print("\n=== Normalized ===")
    print(norm)
    print("\n=== Reconstructed (with placeholder values) ===")
    print(denorm)


if __name__ == "__main__":
    demo()
