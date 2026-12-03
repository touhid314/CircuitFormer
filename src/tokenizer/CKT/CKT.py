"""
CKT - Circuit Tokenizer 
2025, Touhidul Islam
University of Florida
----

Circuit tokenizer based on the Graph Re‑Pair (gRePair) algorithm.
Original Graph RePair paper: https://doi.org/10.1016/j.is.2018.03.002 , https://arxiv.org/pdf/1704.05254

The pipeline:
1) Parse a SPICE‑like netlist into a graph (nets are nodes, devices are edges).
2) Run a simplified gRePair loop that repeatedly finds the most frequent
   connected edge pair (a 2‑edge subgraph), turns it into a macro, and replaces
   all non‑overlapping occurrences with that macro edge.
3) Emit a compact netlist whose “devices” can be either primitives or learned
   sub‑circuits (macros).
4) Support the inverse direction: take a compact netlist + grammar rules and
   expand it back into the fully explicit topology.

The implementation here keeps the algorithm small and dependency‑free. It is
tailored for topology‑only tokenization (values/models are dropped), and it
focuses on reproducible conversions rather than perfect compression ratios.
"""

from __future__ import annotations

# print("DEBUG: Importing CKT.py from " + __file__)

from dataclasses import dataclass
from typing import DefaultDict, Dict, List, Sequence, Set, Tuple

import re
from pathlib import Path

from .normalizer import Normalizer, reconstruct

# -------------------------
# Data structures
# -------------------------


@dataclass
class Edge:
    """One device or macro instance in the graph."""

    eid: int
    label: str
    nodes: Tuple[str, ...]
    name: str
    is_macro: bool = False


@dataclass
class GrammarRule:
    """
    A macro definition produced by gRePair.

    The macro behaves like a single edge with `external_placeholders` as its
    attachment points. Expanding the macro produces two child edges whose node
    order is given by the left/right patterns.
    """

    name: str
    left_label: str
    right_label: str
    external_placeholders: Tuple[str, ...]
    left_pattern: Tuple[str, ...]
    right_pattern: Tuple[str, ...]
    span: int

    @property
    def arity(self) -> int:
        return len(self.external_placeholders)

    @property
    def shared_count(self) -> int:
        return sum(1 for p in self.external_placeholders if p.startswith("s"))


@dataclass
class CompressionResult:
    """Holds the compressed graph and the grammar required to expand it."""

    graph: "NetlistGraph"
    rules: Dict[str, GrammarRule]
    rule_order: List[str]

    def compact_netlist(self) -> str:
        return self.graph.to_netlist()

    def compact_tokens(self) -> List[str]:
        return self.graph.to_tokens()

    def expand(self) -> "NetlistGraph":
        return CKT.expand_graph(self.graph, self.rules)

    def expanded_netlist(self) -> str:
        return self.expand().to_netlist()


class NetlistGraph:
    """
    Lightweight graph for circuit topology (undirected multi‑graph).
    """

    def __init__(self) -> None:
        self.edges: List[Edge] = []
        self._counters: Dict[str, int] = {}
        self._next_eid: int = 0

    # ---- creation helpers -------------------------------------------------
    def add_edge(
        self,
        label: str,
        nodes: Sequence[str],
        *,
        name: str | None = None,
        is_macro: bool = False,
    ) -> Edge:
        if name is None:
            idx = self._counters.get(label, 0) + 1
            self._counters[label] = idx
            name = f"{label}{idx}"
        else:
            self._maybe_bump_counter(label, name)

        edge = Edge(
            eid=self._next_eid,
            label=label,
            nodes=tuple(nodes),
            name=name,
            is_macro=is_macro,
        )
        self.edges.append(edge)
        self._next_eid += 1
        return edge

    def remove_edges(self, ids: Set[int]) -> None:
        """Remove edges whose ids are in `ids`."""
        self.edges = [e for e in self.edges if e.eid not in ids]

    def clone_empty(self) -> "NetlistGraph":
        """Create a fresh graph that shares the naming counters."""
        clone = NetlistGraph()
        clone._counters = dict(self._counters)
        clone._next_eid = self._next_eid
        return clone

    def clone(self) -> "NetlistGraph":
        """Deep copy of the graph structure (edges are copied)."""
        g = self.clone_empty()
        for edge in self.edges:
            g.add_edge(edge.label, edge.nodes, name=edge.name, is_macro=edge.is_macro)
        return g

    # ---- queries / serialization -----------------------------------------
    def adjacency(self) -> DefaultDict[str, List[Edge]]:
        adj: DefaultDict[str, List[Edge]] = DefaultDict(list)
        for edge in self.edges:
            for node in edge.nodes:
                adj[node].append(edge)
        return adj

    def to_netlist(self) -> str:
        """Serialize edges back into a simple topology‑only netlist."""
        lines = []
        for edge in self.edges:
            if edge.nodes:
                lines.append(f"{edge.name} " + " ".join(edge.nodes))
            else:
                lines.append(edge.name)
        return "\n".join(lines)

    def to_normalized_netlist(self) -> str:
        """Serialize edges using labels only (normalized format)."""
        lines = []
        for edge in self.edges:
            if edge.nodes:
                lines.append(f"{edge.label} " + " ".join(edge.nodes))
            else:
                lines.append(edge.label)
        return "\n".join(lines)

    def to_tokens(self) -> List[str]:
        tokens: List[str] = ["<BOS>"]
        for edge in self.edges:
            if edge.is_macro:
                tokens.append(edge.label)
            else:
                tokens.append(edge.label)
            tokens.extend(edge.nodes)
            tokens.append("<SEP>")
        tokens.append("<EOS>")
        return tokens

    # ---- internal utilities ---------------------------------------------
    def _maybe_bump_counter(self, label: str, name: str) -> None:
        match = re.match(rf"{re.escape(label)}(\d+)$", name)
        if match:
            idx = int(match.group(1))
            if idx > self._counters.get(label, 0):
                self._counters[label] = idx


# -------------------------
# Tokenizer / gRePair logic
# -------------------------


@dataclass(frozen=True)
class DigramKey:
    left_label: str
    right_label: str
    left_mask: Tuple[int, ...]
    right_mask: Tuple[int, ...]

    def shared_count(self) -> int:
        return sum(self.left_mask)  # same as sum(right_mask)


@dataclass
class DigramOccurrence:
    key: DigramKey
    left: Edge
    right: Edge
    shared_nodes: Tuple[str, ...]


class CKT:
    """
    Graph Re‑Pair tokenizer for circuit netlists.

    The algorithm keeps to 2‑edge digrams for simplicity; nevertheless it
    produces reusable macro rules and supports full expansion.
    """

    _NODE_COUNTS = {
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
        "H": 5,
        "W": 5,
        "S": 4,
        "U": 3,
        "Z": 3,
        "X": None,  # variable: nodes ... subckt_name
        "A": None,
        "N": None,
        "K": 6,
        "F": 5,
    }
    _GROUND_NAMES = {"0", "gnd"}

    def __init__(
        self,
        min_frequency: int = 2,
        max_rules: int = 32,
        min_gain: int = 1,
        max_arity: int = 8,
        rules_path: str | Path | None = None,
    ) -> None:
        self.min_frequency = min_frequency
        self.max_rules = max_rules
        self.min_gain = min_gain
        self.max_arity = max_arity
        self._next_rule_id = 1
        self._rule_spans: Dict[str, int] = {}
        
        if rules_path:
            self.load_rules(Path(rules_path))

    # ---- public API ------------------------------------------------------
    def tokenize(self, netlist_text: str, *, normalize: bool = True) -> CompressionResult:
        """
        Parse, compress with gRePair, and return both compact graph and grammar.
        """
        if normalize:
            netlist_text = Normalizer().normalize(netlist_text)
        graph = self._netlist_to_graph(netlist_text, skip_title=not normalize)
        return self.compress_graph(graph)

    def encode(self, netlist_text: str, rules: Dict[str, GrammarRule], rule_order: List[str] = None) -> CompressionResult:
        """
        Compress a netlist using an EXISTING grammar (Inference Mode).
        """
        # Normalize
        norm_text = Normalizer().normalize(netlist_text)
        graph = self._netlist_to_graph(norm_text, preserve_nodes=True, skip_title=False)
        
        # Apply rules in order
        if rule_order is None:
            # If no order provided, sort by span or dependency? 
            # Ideally caller provides order. 
            # If not, naive sort by dependency (not implemented here) or just arbitrary.
            # For now assume rules.keys() if None (which might fail dependencies).
            rule_order = list(rules.keys())

        for name in rule_order:
            if name not in rules: continue
            rule = rules[name]
            
            # Try to apply rule repeatedly until no change? 
            # or just once pass? 
            # CKT_infer loop: Applies once per rule in order.
            
            # We work on a copy/candidate logic or direct?
            # CKT_infer used clone_graph to test round-trip safety.
            # Here we assume rules are good and just apply.
            
            self._apply_inference_rule(graph, rule)

        return CompressionResult(graph=graph, rules=rules, rule_order=rule_order)

    def decode(self, tokens: List[str] | str, rules: Dict[str, GrammarRule]) -> str:
        """
        Expand tokens back to SPICE netlist text.
        """
        from .normalizer import reconstruct
        
        token_list: List[str]
        if isinstance(tokens, str):
            token_list = tokens.split()
        else:
            token_list = tokens
            
        # Parse token list to graph
        # Tokens are flattened sequence: Label Node... <SEP>
        graph = self._tokens_to_graph(token_list)
        
        expanded = self.expand_graph(graph, rules)
        
        # Convert to normalized netlist format (Type Node Node ...)
        norm_netlist = expanded.to_normalized_netlist()
        
        # Reconstruct to valid SPICE
        return reconstruct(norm_netlist, clean=False)


    def compress_graph(self, graph: NetlistGraph) -> CompressionResult:
        """
        Run the gRePair compression loop on a pre-built graph.
        """
        self._rule_spans = {}
        rules: Dict[str, GrammarRule] = {}
        rule_order: List[str] = []

        while len(rules) < self.max_rules:
            occurrences_map = self._collect_digrams(graph)
            # Enforce max arity constraint up front.
            occurrences_map = {
                k: v
                for k, v in occurrences_map.items()
                if v and self._digram_arity(k, v[0]) <= self.max_arity
            }
            if not occurrences_map:
                break

            key, occurrences, gain = self._select_best(occurrences_map)
            if (
                occurrences is None
                or len(occurrences) < self.min_frequency
                or gain < self.min_gain
            ):
                break

            macro_label = f"#{len(rules) + 1}"
            rule = self._build_rule(macro_label, key, occurrences[0])

            replacements = self._apply_rule(graph, key, rule, occurrences)
            if replacements == 0:
                break

            rules[macro_label] = rule
            rule_order.append(macro_label)
            self._rule_spans[macro_label] = rule.span
            print(
                f"[CKT] Added rule {macro_label}: {rule.left_label}+{rule.right_label} "
                f"arity={rule.arity} shared={rule.shared_count} span={rule.span}"
            )

        return CompressionResult(graph=graph, rules=rules, rule_order=rule_order)

    def load_rules(self, path: Path) -> None:
        """
        Load grammar rules from a file into this tokenizer instance.
        """
        rules = {}
        order = []
        for line in path.read_text().splitlines():
            s = line.strip()
            if not s:
                continue
            rule = self._parse_rule_line(s)
            rules[rule.name] = rule
            order.append(rule.name)
        
        self.rules = rules
        self.rule_order = order

    def tokenize(self, netlist: str) -> List[str]:
        """
        Tokenize a netlist string using loaded rules.
        Returns a list of token strings.
        """
        if not hasattr(self, "rules") or not self.rules:
            # If no rules loaded, just return raw tokens or raise error?
            # User implies rule-based tokenization.
            # Fallback to no compression if no rules? Or maybe they want raw tokens.
            # Let's assume rules should be loaded.
             pass

        if hasattr(self, "normalize_netlist_topology"):
             netlist = Normalizer().normalize(netlist)
        else:
             netlist = Normalizer().normalize(netlist)

        graph = self._netlist_to_graph(netlist, skip_title=False)
        
        if hasattr(self, "rules") and self.rules:
            for name in self.rule_order:
                rule = self.rules[name]
                self._apply_rule_by_pattern(graph, rule)
        
        return graph.to_tokens()

    def detokenize(self, tokens: List[str]) -> str:
        """
        Reconstruct netlist from tokens.
        """
        graph = self._tokens_to_graph_internal(tokens)
        if hasattr(self, "rules") and self.rules:
             expanded = self.expand_graph(graph, self.rules)
        else:
             expanded = graph # No rules to expand
             
        return reconstruct(expanded.to_normalized_netlist(), clean=False)

    @staticmethod
    def expand_graph(graph: NetlistGraph, rules: Dict[str, GrammarRule]) -> NetlistGraph:
        """
        Expand a compressed graph using the provided grammar rules.
        """
        out = NetlistGraph()
        queue: List[Edge] = list(graph.edges)

        while queue:
            edge = queue.pop(0)
            if edge.label not in rules:
                out.add_edge(edge.label, edge.nodes, name=edge.name or None, is_macro=False)
                continue

            rule = rules[edge.label]
            if len(edge.nodes) != rule.arity:
                print(f"WARNING: Arity mismatch for {edge.label}: expected {rule.arity}, got {len(edge.nodes)}. Skipping expansion.")
                out.add_edge(edge.label, edge.nodes, name=edge.name or None, is_macro=False)
                continue

            # 3) Expand left/right based on patterns
            # map placeholders -> actual nodes
            mapping = dict(zip(rule.external_placeholders, edge.nodes))

            left_nodes = tuple(mapping[p] for p in rule.left_pattern)
            right_nodes = tuple(mapping[p] for p in rule.right_pattern)

            queue.append(
                Edge(
                    eid=-1,
                    label=rule.left_label,
                    nodes=left_nodes,
                    name="",
                )
            )
            queue.append(
                Edge(
                    eid=-1,
                    label=rule.right_label,
                    nodes=right_nodes,
                    name="",
                )
            )

        # Renumber with stable names
        rebuilt = NetlistGraph()
        for edge in out.edges:
            rebuilt.add_edge(edge.label, edge.nodes, name=edge.name or None, is_macro=False)
        return rebuilt

    @staticmethod
    def expand_netlist(compact_netlist: str, rules: Dict[str, GrammarRule]) -> str:
        """
        Parse a compact netlist and expand it to a topology‑only netlist.
        """
        tokenizer = CKT()
        graph = tokenizer._netlist_to_graph(
            compact_netlist,
            preserve_names=True,
            macro_labels=set(rules.keys()),
            skip_title=False,
        )
        expanded = CKT.expand_graph(graph, rules)
        return expanded.to_netlist()

    def _parse_rule_line(self, line: str) -> GrammarRule:
        """
        Parse one line of the rules.txt format.
        """
        import re
        import ast

        m = re.match(
            r"(?P<name>[^:]+):\s*(?P<left_label>[^+]+)\+(?P<right_label>\S+)\s+"
            r"arity=(?P<arity>\d+)\s+shared=(?P<shared>\d+)\s+span=(?P<span>\d+)\s+"
            r"(?:placeholders=(?P<placeholders>\([^)]*\))\s+)?"
            r"left=(?P<left>\([^)]*\))\s+right=(?P<right>\([^)]*\))",
            line.strip(),
        )
        if not m:
            raise ValueError(f"Cannot parse rule line: {line}")

        name = m.group("name").strip()
        left_label = m.group("left_label").strip()
        right_label = m.group("right_label").strip()
        span = int(m.group("span"))

        left_pattern = ast.literal_eval(m.group("left"))
        right_pattern = ast.literal_eval(m.group("right"))
        placeholders_group = m.group("placeholders")
        
        if placeholders_group:
            placeholders = tuple(ast.literal_eval(placeholders_group))
        else:
             # We need _placeholders_from_patterns logic
             placeholders = self._placeholders_from_patterns_static(tuple(left_pattern), tuple(right_pattern))

        return GrammarRule(
            name=name,
            left_label=left_label,
            right_label=right_label,
            external_placeholders=placeholders,
            left_pattern=tuple(left_pattern),
            right_pattern=tuple(right_pattern),
            span=span,
        )

    @staticmethod
    def _placeholders_from_patterns_static(left_pattern: Tuple[str, ...], right_pattern: Tuple[str, ...]) -> Tuple[str, ...]:
        def _ph_order(ph: str) -> int:
            try:
                return int(ph[1:])
            except Exception:
                return 0
        
        shared = sorted({p for p in left_pattern + right_pattern if p.startswith("s")}, key=_ph_order)
        a_uniques = sorted({p for p in left_pattern if p.startswith("a")}, key=_ph_order)
        b_uniques = sorted({p for p in right_pattern if p.startswith("b")}, key=_ph_order)
        return tuple(shared + a_uniques + b_uniques)

    def _apply_rule_by_pattern(self, graph: NetlistGraph, rule: GrammarRule) -> int:
        used: Set[int] = set()
        new_edges: List[Tuple[str, Tuple[str, ...]]] = []
        edges = list(graph.edges)
        
        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                e_left, e_right = edges[i], edges[j]
                if e_left.eid in used or e_right.eid in used:
                    continue
                if e_left.label != rule.left_label or e_right.label != rule.right_label:
                    continue

                mapping: Dict[str, str] = {}
                if not self._unify(rule.left_pattern, e_left.nodes, mapping):
                    continue
                if not self._unify(rule.right_pattern, e_right.nodes, mapping):
                    continue

                used.add(e_left.eid)
                used.add(e_right.eid)
                macro_nodes = tuple(mapping[p] for p in rule.external_placeholders)
                
                # Validation to ensure produced token matches rule arity
                if len(macro_nodes) != len(rule.external_placeholders):
                    # This should logically never happen based on the line above, 
                    # but checks for weird mapping behavior
                    raise ValueError(f"CRITICAL: Macro {rule.name} generated {len(macro_nodes)} nodes but has {len(rule.external_placeholders)} placeholders. Mapping keys: {list(mapping.keys())}")

                if rule.name == "#21":
                     # print(f"DEBUG: Creating #21 edge with nodes: {macro_nodes}")
                     pass

                new_edges.append((rule.name, macro_nodes))

        if not new_edges:
            return 0

        graph.remove_edges(used)
        for label, nodes in new_edges:
            graph.add_edge(label, nodes, is_macro=True)
        return len(new_edges)

    @staticmethod
    def _unify(pattern: Tuple[str, ...], nodes: Tuple[str, ...], mapping: Dict[str, str]) -> bool:
        if len(pattern) != len(nodes):
            return False
        for ph, node in zip(pattern, nodes):
            if ph in mapping and mapping[ph] != node:
                return False
            mapping[ph] = node
        return True

    def _tokens_to_graph_internal(self, tokens: List[str]) -> NetlistGraph:
        graph = NetlistGraph()
        clean_tokens = [t for t in tokens if t not in ("<BOS>", "<EOS>")]
        chunk: List[str] = []

        def _add_chunk(c: List[str]):
            if not c:
                return
            token_name = c[0]
            nodes = tuple(c[1:])
            is_macro = token_name.startswith("#")
            
            name = None
            label = token_name
            
            if not is_macro:
                # If explicit name provided (e.g. "R1"), extract label "R".
                # If only label provided (e.g. "R"), use it as label and let name=None.
                m = re.match(r"^([A-Za-z]+)(\d+)$", token_name)
                if m:
                    label = m.group(1)
                    name = token_name
                else:
                    label = token_name
                    name = None # Auto-generate unique name (R1, R2...)
            
            graph.add_edge(label, nodes, name=name, is_macro=is_macro)

        for t in clean_tokens:
            if t == "<SEP>":
                _add_chunk(chunk)
                chunk = []
            else:
                chunk.append(t)
        _add_chunk(chunk)
        return graph

    # ... existing methods ...
        """
        Expand a compressed graph using the provided grammar rules.
        """
        out = NetlistGraph()
        queue: List[Edge] = list(graph.edges)

        while queue:
            edge = queue.pop(0)
            if edge.label not in rules:
                out.add_edge(edge.label, edge.nodes, name=edge.name or None, is_macro=False)
                continue

            rule = rules[edge.label]
            if len(edge.nodes) != rule.arity:
                print(f"WARNING: Arity mismatch for {edge.label}: expected {rule.arity}, got {len(edge.nodes)}. Skipping expansion.")
                out.add_edge(edge.label, edge.nodes, name=edge.name or None, is_macro=False)
                continue

            # 3) Expand left/right based on patterns
            # map placeholders -> actual nodes
            mapping = dict(zip(rule.external_placeholders, edge.nodes))

            left_nodes = tuple(mapping[p] for p in rule.left_pattern)
            right_nodes = tuple(mapping[p] for p in rule.right_pattern)

            queue.append(
                Edge(
                    eid=-1,
                    label=rule.left_label,
                    nodes=left_nodes,
                    name="",
                )
            )
            queue.append(
                Edge(
                    eid=-1,
                    label=rule.right_label,
                    nodes=right_nodes,
                    name="",
                )
            )

        # Renumber with stable names
        rebuilt = NetlistGraph()
        for edge in out.edges:
            rebuilt.add_edge(edge.label, edge.nodes, name=edge.name or None, is_macro=False)
        return rebuilt

    @staticmethod
    def expand_netlist(compact_netlist: str, rules: Dict[str, GrammarRule]) -> str:
        """
        Parse a compact netlist and expand it to a topology‑only netlist.
        """
        tokenizer = CKT()
        graph = tokenizer._netlist_to_graph(
            compact_netlist,
            preserve_names=True,
            macro_labels=set(rules.keys()),
            skip_title=False,
        )
        expanded = tokenizer.expand_graph(graph, rules)
        return expanded.to_netlist()

    def _apply_inference_rule(self, graph: NetlistGraph, rule: GrammarRule) -> int:
        """
        Apply a rule using pattern matching on node positions.
        """
        used: Set[int] = set()
        new_edges: List[Tuple[str, Tuple[str, ...]]] = []
        edges = list(graph.edges)

        for i in range(len(edges)):
            for j in range(i + 1, len(edges)):
                e_left, e_right = edges[i], edges[j]
                if e_left.eid in used or e_right.eid in used:
                    continue
                # Orientation must match the rule's labels.
                if e_left.label != rule.left_label or e_right.label != rule.right_label:
                    continue

                mapping: Dict[str, str] = {}
                if not self._unify(rule.left_pattern, e_left.nodes, mapping):
                    continue
                if not self._unify(rule.right_pattern, e_right.nodes, mapping):
                    continue

                used.add(e_left.eid)
                used.add(e_right.eid)
                macro_nodes = tuple(mapping[p] for p in rule.external_placeholders)
                
                new_edges.append((rule.name, macro_nodes))

        if not new_edges:
            return 0

        graph.remove_edges(used)
        for label, nodes in new_edges:
            graph.add_edge(label, nodes, is_macro=True)
        return len(new_edges)

    @staticmethod
    def _unify(pattern: Tuple[str, ...], nodes: Tuple[str, ...], mapping: Dict[str, str]) -> bool:
        if len(pattern) != len(nodes):
            return False
        for ph, node in zip(pattern, nodes):
            if ph in mapping and mapping[ph] != node:
                return False
            mapping[ph] = node
        return True

    # ---- gRePair internals ----------------------------------------------
    def _collect_digrams(self, graph: NetlistGraph) -> Dict[DigramKey, List[DigramOccurrence]]:
        adjacency = graph.adjacency()
        occurrences: Dict[DigramKey, List[DigramOccurrence]] = {}
        seen_pairs: Set[Tuple[int, int]] = set()

        for edges_at_node in adjacency.values():
            count = len(edges_at_node)
            for i in range(count):
                for j in range(i + 1, count):
                    e1 = edges_at_node[i]
                    e2 = edges_at_node[j]
                    pair_id = (min(e1.eid, e2.eid), max(e1.eid, e2.eid))
                    if pair_id in seen_pairs:
                        continue
                    seen_pairs.add(pair_id)

                    shared_set = set(e1.nodes).intersection(e2.nodes)
                    if not shared_set:
                        continue
                    # Preserve a deterministic order: first as seen in left edge,
                    # then any remaining as seen in right edge.
                    ordered_shared: List[str] = []
                    for node in e1.nodes:
                        if node in shared_set and node not in ordered_shared:
                            ordered_shared.append(node)
                    for node in e2.nodes:
                        if node in shared_set and node not in ordered_shared:
                            ordered_shared.append(node)
                    shared_nodes = tuple(ordered_shared)

                    key, left, right = self._canonical_key(e1, e2, shared_nodes)
                    occ = DigramOccurrence(
                        key=key,
                        left=left,
                        right=right,
                        shared_nodes=shared_nodes,
                    )
                    occurrences.setdefault(key, []).append(occ)

        return occurrences

    def _select_best(
        self, occ_map: Dict[DigramKey, List[DigramOccurrence]]
    ) -> Tuple[DigramKey | None, List[DigramOccurrence] | None, int]:
        if not occ_map:
            return None, None, 0

        best_key: DigramKey | None = None
        best_occ: List[DigramOccurrence] | None = None
        best_gain = 0

        for key, occs in occ_map.items():
            span_left = self._label_span(key.left_label)
            span_right = self._label_span(key.right_label)
            digram_span = span_left + span_right
            freq = len(occs)
            gain = (digram_span - 1) * freq - digram_span  # MDL-like utility

            if best_occ is None or gain > best_gain or (
                gain == best_gain and len(occs) > len(best_occ)
            ):
                best_key, best_occ, best_gain = key, occs, gain
            elif best_occ and gain == best_gain and len(occs) == len(best_occ):
                candidate = (key.left_label, key.right_label, key.left_mask, key.right_mask)
                current = (
                    best_key.left_label,
                    best_key.right_label,
                    best_key.left_mask,
                    best_key.right_mask,
                )
                if candidate < current:
                    best_key, best_occ, best_gain = key, occs, gain

        return best_key, best_occ, best_gain

    def _canonical_key(
        self, e1: Edge, e2: Edge, shared: Tuple[str, ...]
    ) -> Tuple[DigramKey, Edge, Edge]:
        """
        Produce a deterministic orientation for a digram and its key.
        """
        def mask(edge: Edge) -> Tuple[int, ...]:
            shared_set = set(shared)
            return tuple(1 if n in shared_set else 0 for n in edge.nodes)

        left_edge, right_edge = e1, e2
        left_mask, right_mask = mask(e1), mask(e2)

        if (e2.label, right_mask, len(e2.nodes)) < (e1.label, left_mask, len(e1.nodes)):
            left_edge, right_edge = e2, e1
            left_mask, right_mask = right_mask, left_mask

        key = DigramKey(
            left_label=left_edge.label,
            right_label=right_edge.label,
            left_mask=left_mask,
            right_mask=right_mask,
        )
        return key, left_edge, right_edge

    def _build_rule(
        self, macro_label: str, key: DigramKey, occurrence: DigramOccurrence
    ) -> GrammarRule:
        shared_nodes = list(occurrence.shared_nodes)
        shared_map = {node: f"s{idx}" for idx, node in enumerate(shared_nodes)}

        def unique_order(edge: Edge, mask_bits: Tuple[int, ...], prefix: str) -> Tuple[List[str], Dict[str, str]]:
            uniques = [n for n, bit in zip(edge.nodes, mask_bits) if bit == 0]
            mapping = {node: f"{prefix}{idx}" for idx, node in enumerate(uniques)}
            return uniques, mapping

        left_uniques, left_unique_map = unique_order(
            occurrence.left, key.left_mask, "a"
        )
        right_uniques, right_unique_map = unique_order(
            occurrence.right, key.right_mask, "b"
        )

        def pattern(edge: Edge, mask_bits: Tuple[int, ...]) -> Tuple[str, ...]:
            seq: List[str] = []
            for node, bit in zip(edge.nodes, mask_bits):
                if bit:
                    seq.append(shared_map[node])
                elif edge is occurrence.left:
                    seq.append(left_unique_map[node])
                else:
                    seq.append(right_unique_map[node])
            return tuple(seq)

        left_pattern = pattern(occurrence.left, key.left_mask)
        right_pattern = pattern(occurrence.right, key.right_mask)

        placeholders: List[str] = []
        placeholders.extend(shared_map[node] for node in shared_nodes)
        placeholders.extend(left_unique_map[node] for node in left_uniques)
        placeholders.extend(right_unique_map[node] for node in right_uniques)

        span_left = self._label_span(key.left_label)
        span_right = self._label_span(key.right_label)

        return GrammarRule(
            name=macro_label,
            left_label=key.left_label,
            right_label=key.right_label,
            external_placeholders=tuple(placeholders),
            left_pattern=left_pattern,
            right_pattern=right_pattern,
            span=span_left + span_right,
        )

    def _digram_arity(self, key: DigramKey, occurrence: DigramOccurrence) -> int:
        """
        Compute the arity (number of external attachment points) a rule from this digram
        would have, without constructing the full rule object.
        """
        shared = len(occurrence.shared_nodes)
        left_uniques = sum(1 for bit in key.left_mask if bit == 0)
        right_uniques = sum(1 for bit in key.right_mask if bit == 0)
        return shared + left_uniques + right_uniques

    def _apply_rule(
        self,
        graph: NetlistGraph,
        key: DigramKey,
        rule: GrammarRule,
        occurrences: List[DigramOccurrence],
    ) -> int:
        used: Set[int] = set()
        new_edges: List[Tuple[str, Tuple[str, ...]]] = []

        ordered = sorted(
            occurrences,
            key=lambda o: (min(o.left.eid, o.right.eid), max(o.left.eid, o.right.eid)),
        )

        for occ in ordered:
            if occ.left.eid in used or occ.right.eid in used:
                continue
            used.add(occ.left.eid)
            used.add(occ.right.eid)

            macro_nodes = self._nodes_for_occurrence(occ, key, rule)
            new_edges.append((rule.name, macro_nodes))

        if not new_edges:
            return 0

        graph.remove_edges(used)
        for label, nodes in new_edges:
            graph.add_edge(label, nodes, is_macro=True)

        return len(new_edges)

    def _nodes_for_occurrence(
        self, occ: DigramOccurrence, key: DigramKey, rule: GrammarRule
    ) -> Tuple[str, ...]:
        """
        Map rule placeholders -> concrete nodes using the occurrence, then emit macro
        node order following rule.external_placeholders. This keeps placeholder ordering
        stable across different occurrences of the same digram.
        """
        placeholder_map: Dict[str, str] = {}
        for node, placeholder in zip(occ.left.nodes, rule.left_pattern):
            placeholder_map.setdefault(placeholder, node)
        for node, placeholder in zip(occ.right.nodes, rule.right_pattern):
            placeholder_map.setdefault(placeholder, node)

        return tuple(placeholder_map[p] for p in rule.external_placeholders)

    # ---- netlist parsing helpers ----------------------------------------
    def _label_span(self, label: str) -> int:
        """
        Number of primitive edges represented by a label (1 for primitives).
        """
        return self._rule_spans.get(label, 1)

    def _netlist_to_graph(
        self,
        netlist: str,
        *,
        preserve_names: bool = False,
        preserve_nodes: bool = False,
        macro_labels: Set[str] | None = None,
        skip_title: bool = True,
    ) -> NetlistGraph:
        lines = self._join_continuations(netlist)
        cleaned = self._strip_non_elements(lines, skip_title=skip_title)

        node_map: Dict[str, str] = {}
        edges: List[Tuple[str, List[str], str]] = []  # label, nodes, name

        # Reserve ground if present anywhere
        def is_ground(token: str) -> bool:
            return token.strip().lower() in self._GROUND_NAMES

        has_ground = False
        for line in cleaned:
            tokens = line.split()
            if not tokens:
                continue
            name = tokens[0]
            label = self._label_for_name(name, macro_labels)
            if not label:
                continue
            nodes_tokens = (
                tokens[1:]
                if macro_labels and label in macro_labels
                else self._extract_nodes(tokens)
            )
            if any(is_ground(n) for n in nodes_tokens):
                has_ground = True
                break

        next_node_id = 1 if has_ground else 0

        def node_id(token: str) -> str:
            nonlocal next_node_id
            if is_ground(token):
                return "0"
            clean = re.sub(r"[+,]", "", token)
            if preserve_nodes:
                return clean
            if clean not in node_map:
                node_map[clean] = str(next_node_id)
                next_node_id += 1
            return node_map[clean]

        element_counters: Dict[str, int] = {}

        for line in cleaned:
            tokens = line.split()
            if not tokens:
                continue
            name = tokens[0]
            label = self._label_for_name(name, macro_labels)
            if not label:
                continue

            nodes_tokens = (
                tokens[1:]
                if macro_labels and label in macro_labels
                else self._extract_nodes(tokens)
            )
            normalized_nodes = [node_id(n) for n in nodes_tokens]
            elem_name = name if preserve_names else None
            if not preserve_names:
                element_counters[label] = element_counters.get(label, 0) + 1
                elem_name = f"{label}{element_counters[label]}"

            edges.append((label, normalized_nodes, elem_name))

        graph = NetlistGraph()
        for label, nodes, name in edges:
            graph.add_edge(label, nodes, name=name, is_macro=False)

        return graph

    def _tokens_to_graph(self, tokens: List[str]) -> NetlistGraph:
        """
        Parse a flattened token sequence back into a NetlistGraph.
        Format expected: <BOS> (optional) [Label Node... <SEP>]... <EOS> (optional)
        """
        graph = NetlistGraph()
        # Remove BOS/EOS if present
        clean_tokens = [t for t in tokens if t not in ("<BOS>", "<EOS>")]
        
        # Split by separator <SEP>
        # Each chunk is [Label, Node, Node...]
        chunk: List[str] = []
        for t in clean_tokens:
            if t == "<SEP>":
                if chunk:
                    label = chunk[0]
                    nodes = tuple(chunk[1:])
                    # Identify if macro from label?
                    # We treat Z... as macro if it matches pattern? 
                    # But graph doesn't strictly need to know is_macro for expansion 
                    # as long as expand_graph checks rules.
                    # However, to be cleaner, we can check Z prefix.
                    is_macro = label.startswith("Z")
                    graph.add_edge(label, nodes, is_macro=is_macro)
                    chunk = []
            else:
                chunk.append(t)
        
        # Handle trailing chunk if implicit separator (shouldn't happen with strict tokenizer but safe)
        if chunk:
            label = chunk[0]
            nodes = tuple(chunk[1:])
            is_macro = label.startswith("Z")
            graph.add_edge(label, nodes, is_macro=is_macro)
            
        return graph

    def _label_for_name(self, name: str, macro_labels: Set[str] | None) -> str | None:
        if macro_labels:
            for macro in macro_labels:
                if name.startswith(macro):
                    return macro
        up = name.upper()
        if up.startswith("VD"):
            return "VD"
        if up.startswith("LD"):
            return "LD"
        prefix = name[0].upper()
        if prefix.isalpha():
            return prefix
        return None

    def _extract_nodes(self, tokens: Sequence[str]) -> List[str]:
        name = tokens[0]
        up = name.upper()
        label = "VD" if up.startswith("VD") else "LD" if up.startswith("LD") else name[0].upper()
        if label in self._NODE_COUNTS:
            count = self._NODE_COUNTS[label]
            if count is None:
                # subckt call: nodes ... subckt_name
                # Heuristic: if last token is numeric (normalized node), treat as node.
                # If non-numeric (model name), strip it.
                if len(tokens) >= 3:
                     last = tokens[-1]
                     # Check if it looks like a node ID (integer)
                     if re.match(r"^\d+$", last):
                         return tokens[1:]
                     return tokens[1:-1]
                return tokens[1:]
            return tokens[1 : 1 + count]
        return tokens[1:3]

    def _join_continuations(self, netlist: str) -> List[str]:
        lines: List[str] = []
        buf = ""
        for raw in netlist.splitlines():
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

    def _strip_non_elements(self, lines: List[str], skip_title: bool = True) -> List[str]:
        cleaned: List[str] = []
        title_skipped = not skip_title
        element_prefixes = set("RCLVIDQJBMTEGHWKFX")

        for line in lines:
            s = line.strip()
            if not s:
                continue
            if s.startswith("*") or s.startswith("."):
                continue

            first_char = s[0].upper()
            is_element = first_char.isalpha() and first_char in element_prefixes

            # If the first non-comment line doesn't contain any digit in its first token,
            # treat it as a title line even if it starts with an element letter.
            first_tok = s.split()[0]
            if not title_skipped and not re.search(r"\d", first_tok):
                title_skipped = True
                continue

            if not title_skipped and not is_element:
                title_skipped = True
                continue

            s = s.split(";", 1)[0].rstrip()
            if s:
                cleaned.append(s)

        return cleaned


def demo() -> None:
    """
    Minimal demo when running this file directly.
    """
    sample = """
Bipolar Folded Cascode Variant F
VCC 1 0 5V
Q2 3 2 1 2N2907
Q1 5 4 3 2N2222
I1 3 0 1mA
Vb2 2 0 4V
Vb 4 0 2V
* 0:GND 1:VCC 2:Vb2 3:node_mid 4:Vb 5:Rout
    """

    tokenizer = CKT(min_frequency=2, max_rules=10)
    result = tokenizer.tokenize(sample)

    print("=== Compact netlist ===")
    print(result.compact_netlist())
    print("\n=== Grammar rules ===")
    for name in result.rule_order:
        rule = result.rules[name]
        print(
            f"{rule.name}: {rule.left_label} + {rule.right_label} "
            f"shared={rule.shared_count} arity={rule.arity}"
        )
    print("\n=== Expanded topology ===")
    print(result.expanded_netlist())


if __name__ == "__main__":
    demo()
