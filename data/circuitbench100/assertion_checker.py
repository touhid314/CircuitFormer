"""Assertion-based verification pipeline for CircuitBench netlists.

Verifies any SPICE netlist against the code-checkable assertions stored in
cktbench100_with_assertions.json. Assertions are purely structural (topology),
never value-based, and never depend on node naming.

Usage:
    # verify one netlist against the assertions of test case <id>
    python assertion_checker.py --id 5 --netlist my_generated.cir

    # netlist from stdin
    type my.cir | python assertion_checker.py --id 5

    # audit reference netlists
    python assertion_checker.py --self-test

Assertion schema (JSON objects in the "assertions" list of each test case):
    {"check": "topology", "branches": ["NMOS out gate src", "R rail out"]}
    {"check": "coupled_inductors"}  # K references two distinct L instances
    {"check": "count",   "device": "NMOS", "min": 2, "max": 2}
    {"check": "motif",   "name": "diff_pair_mos", "min": 1}
    {"check": "series",  "a": "R", "b": "D"}        # share a degree-2 internal net
    {"check": "parallel","a": "R", "b": "C"}        # share both nets
    {"check": "grounded","device": "C", "min": 2}    # >=1 terminal on node 0
    {"check": "ungrounded","device": "L", "min": 2}  # no terminal on node 0
    {"check": "all_nets_degree", "value": 2}         # single-loop circuits
    {"check": "source_kind", "kind": "PULSE"}        # PULSE/SIN/PWL/AC in a V/I line
    {"check": "any", "of": [ <assertion>, ... ]}     # at least one must hold

Device classes: single SPICE letters (R C L D Q M J Z S V I E F G H K T X)
plus semantic classes NMOS, PMOS, NPN, PNP.
In topology branches, a transistor with unspecified polarity can occupy either
polarity role within its family. Explicit polarity must match a typed role.

Motifs: diode_connected_mos, diode_connected_bjt, cmos_inverter, cmos_tgate,
current_mirror_mos, current_mirror_bjt, diff_pair_mos, diff_pair_bjt,
cascode_mos, cascode_bjt, push_pull_mos, push_pull_bjt, darlington,
cross_coupled_mos, parallel_mos, parallel_bjt.
"""

import argparse
import itertools
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TESTSET = os.path.join(HERE, "cktbench100_with_assertions.json")

GROUND = "0"

NPN_PARTS = {"2N2222", "2N3904", "BC108", "BC547", "BF173", "BC547B", "QNPN", "NPN"}
PNP_PARTS = {"2N2907", "2N3906", "BC557", "BC557B", "BC177", "QPNP", "PNP"}


# Subcircuit expansion

class NetlistError(ValueError):
    pass


def pin_indices(device, declarations):
    args = device.raw.split()[1:]
    kind = device.dtype
    if kind == 'K':
        return []
    if kind in 'MQJZST':
        count = 4 if kind in 'MST' else 3
        if kind == 'Q' and len(args) > 4 and args[4] in declarations:
            count = 4
        return list(range(count))
    if kind in 'EG':
        poly = re.fullmatch(r'POLY\((\d+)\)', args[2])
        return ([0, 1] + list(range(3, 3 + 2 * int(poly[1])))
                if poly else list(range(4)))
    return [0, 1]


def expand(lines, parse_flat, model_types, make_device):
    """Expand X instances with lexical definitions, private nodes and names.

    If no top-level devices exist, one unreferenced definition is accepted as
    the requested reusable circuit. Multiple unrelated roots are ambiguous.
    """
    root = {'name': '<ROOT>', 'ports': [], 'lines': [], 'defs': {}, 'parent': None}
    scope = root
    globals_ = {'0'}
    in_control = False
    for original in lines:
        tokens = original.upper().split()
        if not tokens:
            continue
        command = tokens[0]
        if command == '.CONTROL':
            in_control = True
            continue
        if command == '.ENDC':
            in_control = False
            continue
        if in_control:
            continue
        if command in ('.IF', '.ELSEIF', '.ELSE', '.ENDIF', '.FOR', '.ENDFOR', '.WHILE', '.ENDW'):
            raise NetlistError('unsupported topology-generating directive ' + command)
        if command == '.SUBCKT':
            if len(tokens) < 2 or tokens[1] in scope['defs']:
                raise NetlistError('missing or duplicate subcircuit name')
            ports = []
            for token in tokens[2:]:
                if '=' in token or token == 'PARAMS:':
                    break
                ports.append(token)
            if len(ports) != len(set(ports)):
                raise NetlistError('duplicate subcircuit port')
            child = {'name': tokens[1], 'ports': ports, 'lines': [],
                     'defs': {}, 'parent': scope}
            scope['defs'][child['name']] = child
            scope = child
        elif command == '.ENDS':
            if scope is root or (len(tokens) > 1 and tokens[1] != scope['name']):
                raise NetlistError('unmatched .ENDS')
            scope = scope['parent']
        elif command == '.END':
            if scope is not root:
                raise NetlistError('.END inside subcircuit')
            break
        elif command == '.GLOBAL':
            globals_.update(tokens[1:])
        else:
            scope['lines'].append(original)
    if scope is not root:
        raise NetlistError('unterminated subcircuit ' + scope['name'])

    def declarations(s):
        result = declarations(s['parent']) if s['parent'] else {}
        result.update(model_types(s['lines']))
        return result

    def instance(line):
        words = line.upper().split()
        if not words or not words[0].startswith('X'):
            return None
        positional = []
        for word in words[1:]:
            if '=' in word or word == 'PARAMS:':
                break
            positional.append(word)
        if not positional:
            raise NetlistError('missing subcircuit target: ' + words[0])
        return words[0], positional[:-1], positional[-1]

    def lookup(s, name):
        while s:
            if name in s['defs']:
                return s['defs'][name]
            s = s['parent']
        raise NetlistError('undefined subcircuit ' + name)

    def contents(s):
        models = declarations(s)
        devices = parse_flat(s['lines'], models)
        instances = [x for line in s['lines'] if (x := instance(line))]
        names = [d.name for d in devices] + [x[0] for x in instances]
        if len(names) != len(set(names)):
            raise NetlistError('duplicate device instance in scope ' + s['name'])
        return devices, instances, models

    output = []

    def visit(s, prefix, ports, active):
        if id(s) in active or len(active) >= 64:
            raise NetlistError('recursive or excessively deep subcircuit ' + s['name'])
        active = active | {id(s)}
        devices, instances, models = contents(s)

        def net(name):
            if name in globals_:
                return name
            return ports.get(name, prefix + name)

        for device in devices:
            tokens = device.raw.split()
            tokens[0] = prefix + device.name
            for i in pin_indices(device, models):
                if i + 1 >= len(tokens):
                    raise NetlistError('incomplete terminals: ' + device.name)
                tokens[i + 1] = net(tokens[i + 1])
            if device.dtype in 'FH':
                tokens[3] = prefix + tokens[3]
            elif device.dtype == 'K':
                tokens[1:3] = [prefix + name for name in tokens[1:3]]
            output.append(make_device(tokens[0], device.dtype,
                                      [net(n) for n in device.nets], device.model,
                                      ' '.join(tokens), device.model_type))
            if len(output) > 100000:
                raise NetlistError('expanded circuit exceeds 100000 devices')
        for name, nodes, target in instances:
            definition = lookup(s, target)
            if len(nodes) != len(definition['ports']):
                raise NetlistError('subcircuit port count mismatch: ' + name)
            visit(definition, prefix + name + '::',
                  dict(zip(definition['ports'], map(net, nodes))), active)

    devices, instances, _ = contents(root)
    if not devices and not instances and root['defs']:
        referenced = set()
        for definition in root['defs'].values():
            for line in definition['lines']:
                inst = instance(line)
                if inst:
                    referenced.add(inst[2])
        choices = [s for name, s in root['defs'].items() if name not in referenced]
        if len(choices) != 1:
            raise NetlistError('ambiguous or recursive standalone subcircuits; provide a top-level X instance')
        definition = choices[0]
        visit(definition, definition['name'] + '::',
              {port: port for port in definition['ports']}, set())
    else:
        visit(root, '', {}, set())
    return output


# Structural graph checks

def signal_components(devices, return_node='0'):
    incidence = {}
    for d in devices:
        for n in set(d.nets) - {return_node}:
            incidence.setdefault(n, set()).add(d)
    pending = set(devices)
    while pending:
        component = {pending.pop()}
        frontier = list(component)
        while frontier:
            d = frontier.pop()
            for n in set(d.nets) - {return_node}:
                joined = pending & incidence[n]
                pending -= joined
                component |= joined
                frontier.extend(joined)
        yield component


def cyclic_branches(devices):
    """Keep edges with an alternate endpoint path; parallel edges stay distinct."""
    adjacency = {}
    for edge in devices:
        a, b = edge.nets
        adjacency.setdefault(a, []).append((b, edge))
        adjacency.setdefault(b, []).append((a, edge))
    cyclic = set()
    for edge in devices:
        start, end = edge.nets
        reached, pending = {start}, [start]
        while pending and end not in reached:
            for neighbor, other in adjacency[pending.pop()]:
                if other is not edge and neighbor not in reached:
                    reached.add(neighbor)
                    pending.append(neighbor)
        if end in reached:
            cyclic.add(edge)
    return cyclic


def closed_network(devices, minimum):
    branches = {d for d in devices if d.dtype in minimum and len(set(d.nets)) == 2}
    for component in signal_components(cyclic_branches(branches)):
        if all(sum(d.dtype == kind for d in component) >= n for kind, n in minimum.items()):
            return True
    return False


def lc_ladder(devices, order=None, series_start_load=False):
    """Check the entire R/L/C-connected low-pass ladder section.

    L branches form a simple path; every inner path node has one shunt C,
    endpoints have zero or one shunt C. R terminations are allowed. Reactive
    elements in separate networks sharing only the return are not counted.
    """
    branches = {d for d in devices if d.dtype in 'RLC' and len(set(d.nets)) == 2}
    returns = {n for d in branches if d.dtype == 'C' for n in d.nets}
    for ret in returns:
        for component in signal_components(branches, ret):
            inductors = [d for d in component if d.dtype == 'L']
            capacitors = [d for d in component if d.dtype == 'C']
            if not inductors or not capacitors:
                continue
            count = len(inductors) + len(capacitors)
            if order is not None and count != order:
                continue
            if series_start_load and count % 2 != 1:
                continue
            path = {}
            for d in inductors:
                a, b = d.nets
                path.setdefault(a, []).append(b)
                path.setdefault(b, []).append(a)
            if ret in path or len(path) != len(inductors) + 1:
                continue
            ends = [n for n, neighbors in path.items() if len(neighbors) == 1]
            if len(ends) != 2 or any(len(ns) not in (1, 2) for ns in path.values()):
                continue
            visited, pending = set(), [ends[0]]
            while pending:
                n = pending.pop()
                if n not in visited:
                    visited.add(n)
                    pending.extend(path[n])
            if visited != set(path):
                continue
            shunts = {n: 0 for n in path}
            for d in capacitors:
                other = set(d.nets) - {ret}
                if ret not in d.nets or len(other) != 1 or not other <= path.keys():
                    break
                shunts[next(iter(other))] += 1
            else:
                if any(shunts[n] != 1 for n in path if n not in ends):
                    continue
                if any(shunts[n] > 1 for n in ends):
                    continue
                if series_start_load:
                    if any(shunts[n] for n in ends):
                        continue
                    # Permit one or multiple series load resistors, but no
                    # shortcut through the other ladder nodes or sources.
                    resistors = [d for d in component if d.dtype == 'R']
                    loaded = False
                    for endpoint in ends:
                        reached, frontier = {endpoint}, [endpoint]
                        while frontier:
                            n = frontier.pop()
                            for d in resistors:
                                if n in d.nets:
                                    for other in set(d.nets) - reached:
                                        if other not in path or other == endpoint:
                                            reached.add(other)
                                            frontier.append(other)
                        loaded |= ret in reached
                    if not loaded:
                        continue
                return True
    return False

# ----------------------------------------------------------------------------
# Netlist parsing
# ----------------------------------------------------------------------------

class Device:
    def __init__(self, name, dtype, nets, model, raw, model_type=""):
        self.name = name          # instance name, e.g. M1
        self.dtype = dtype        # single letter, e.g. 'M'
        self.nets = nets          # graph terminals (bulk / control excluded)
        self.model_type = model_type
        self.model = model        # model token if identifiable, else ''
        self.raw = raw            # original line (uppercased)

    # --- semantic classes -----------------------------------------------
    def is_nmos(self):
        return self.dtype == "M" and self.model_type == "NMOS"

    def is_pmos(self):
        return self.dtype == "M" and self.model_type == "PMOS"

    def is_npn(self):
        return self.dtype == "Q" and self.model_type == "NPN"

    def is_pnp(self):
        return self.dtype == "Q" and self.model_type == "PNP"

    def matches(self, cls):
        cls = cls.upper()
        if cls == "NMOS":
            return self.is_nmos()
        if cls == "PMOS":
            return self.is_pmos()
        if cls == "NPN":
            return self.is_npn()
        if cls == "PNP":
            return self.is_pnp()
        return self.dtype == cls

    # --- terminal accessors (transistors) --------------------------------
    @property
    def drain(self):
        return self.nets[0] if self.dtype in "MJZ" else None

    @property
    def gate(self):
        return self.nets[1] if self.dtype in "MJZ" else None

    @property
    def source(self):
        return self.nets[2] if self.dtype in "MJZ" else None

    @property
    def collector(self):
        return self.nets[0] if self.dtype == "Q" else None

    @property
    def base(self):
        return self.nets[1] if self.dtype == "Q" else None

    @property
    def emitter(self):
        return self.nets[2] if self.dtype == "Q" else None


WAVEFORM_KEYWORDS = ("DC", "AC", "SIN", "SINE", "PULSE", "PWL", "EXP", "POLY", "AM(")


def _value_like(tok):
    """Recognize numeric, symbolic, and waveform values without resolving them."""
    return bool(tok) and (tok[0].isdigit() or tok[0] in ".-+{'\""
                          or any(tok.upper().startswith(k) for k in WAVEFORM_KEYWORDS))


def _logical_lines(text):
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        line = re.split(r";|\$", line, maxsplit=1)[0].strip()
        if not line:
            continue
        if line.startswith("+") and lines:
            lines[-1] += " " + line[1:].strip()
        else:
            lines.append(line)
    return lines


def _model_types(lines):
    aliases = {"NCH": "NMOS", "PCH": "PMOS"}
    declarations = {}
    for line in lines:
        match = re.match(r"\.MODEL\s+(\S+)\s+([A-Z0-9_]+)", line, re.I)
        if match:
            name, kind = (v.upper() for v in match.groups())
            declarations[name] = aliases.get(kind, kind)
    return declarations


def _polarity(model, declarations):
    # Explicit declarations override model-name hints. Never invent polarity.
    if model in declarations:
        return declarations[model]
    if "PMOS" in model or "PCH" in model:
        return "PMOS"
    if "NMOS" in model or "NCH" in model:
        return "NMOS"
    if model in PNP_PARTS or "PNP" in model:
        return "PNP"
    if model in NPN_PARTS or "NPN" in model:
        return "NPN"
    return ""


def parse_netlist(text):
    """Parse structural netlists and expand scoped subcircuit instances."""
    return expand(_logical_lines(text), _parse_flat, _model_types, Device)


def _parse_flat(lines, declarations):
    devices = []
    model_position = {"D": 2, "Q": 3, "M": 4, "J": 3, "Z": 3, "S": 4}
    for line in lines:
        if line.startswith(".") or line.startswith("+"):
            continue
        toks = line.upper().split()
        name, args = toks[0], toks[1:]
        dtype = name[0]
        # Legacy exports sometimes have un-commented prose titles. Restrict
        # this exception to recognizable title phrases, not instance spelling.
        if (not devices and re.fullmatch(
                r'(?:DIODE|TRANSISTOR|MOSFET|JFET|CURRENT|VOLTAGE) .+ (?:CIRCUIT|SCHEMATIC)',
                line.upper()) and not re.search(r'[0-9=]', line)):
            continue
        if dtype not in "RCLDQMJZSVIEFGHKT":
            continue
        nets, model, model_type = [], "", ""
        if dtype in "RCLVI":
            if len(args) < 3 or not _value_like(args[2]):
                continue
            nets = args[:2]
        elif dtype in model_position:
            pos = model_position[dtype]
            if len(args) <= pos:
                continue
            # Four-terminal BJT syntax: Qname C B E SUBSTRATE MODEL.
            if dtype == "Q" and len(args) > 4 and args[4] in declarations:
                pos = 4
            model = args[pos]
            model_type = _polarity(model, declarations)
            if dtype in "QMJZ":
                nets = args[:3]
            else:
                nets = args[:2]
        elif dtype in "EGFH":
            minimum = 4 if dtype in "FH" else 5
            if len(args) < minimum or not _value_like(args[minimum - 1]):
                continue
            nets = args[:2]
        elif dtype == "T":
            if len(args) < 5 or not any("=" in t for t in args[4:]):
                continue
            nets = args[:4]
        elif dtype == "K":
            if len(args) < 3 or not _value_like(args[2]):
                continue
        devices.append(Device(name, dtype, nets, model, line.upper(), model_type))
    return devices


def parsing_diagnostics(text):
    """Report unresolved information instead of silently assigning N polarity."""
    try:
        devices = parse_netlist(text)
        notes = []
    except NetlistError as exc:
        devices = []
        notes = ['parse error: ' + str(exc)]
    notes += ["%s: unknown transistor polarity for model %s" % (d.name, d.model)
             for d in devices
             if d.dtype in "MQ" and d.model_type not in ("NMOS", "PMOS", "NPN", "PNP")]
    if re.search(r"^\s*\.SUBCKT\b|^\s*X\S*\s", text, re.M | re.I):
        notes.append("Hierarchical netlist: scoped X expansion or one standalone root definition")
    if re.search(r"^\s*B\S*\s", text, re.M | re.I):
        notes.append("Behavioral B sources are not mapped to primitive I/V assertions")
    return notes


def _same_polarity(a, b):
    return a.model_type in ("NMOS", "PMOS", "NPN", "PNP") and a.model_type == b.model_type


def net_degree_map(devices):
    deg = {}
    for d in devices:
        for n in d.nets:
            deg.setdefault(n, []).append(d)
    return deg


# ----------------------------------------------------------------------------
# Motif detectors
# ----------------------------------------------------------------------------

def _mos(devs):
    return [d for d in devs if d.dtype == "M"]


def _bjt(devs):
    return [d for d in devs if d.dtype == "Q"]


def motif_diode_connected_mos(devs, deg):
    return sum(1 for d in _mos(devs) if d.gate == d.drain)


def motif_diode_connected_bjt(devs, deg):
    return sum(1 for d in _bjt(devs) if d.base == d.collector)


def motif_cmos_inverter(devs, deg):
    n = 0
    for a, b in itertools.product(_mos(devs), _mos(devs)):
        if a.is_nmos() and b.is_pmos() and a.gate == b.gate and a.drain == b.drain:
            n += 1
    return n


def motif_cmos_tgate(devs, deg):
    n = 0
    for a, b in itertools.product(_mos(devs), _mos(devs)):
        if a.is_nmos() and b.is_pmos():
            if {a.drain, a.source} == {b.drain, b.source}:
                n += 1
    return n


def motif_current_mirror_mos(devs, deg):
    n = 0
    mos = _mos(devs)
    for a, b in itertools.combinations(mos, 2):
        if not _same_polarity(a, b):
            continue
        if a.gate == b.gate and a.source == b.source:
            if a.gate == a.drain or b.gate == b.drain:
                n += 1
    return n


def motif_current_mirror_bjt(devs, deg):
    n = 0
    for a, b in itertools.combinations(_bjt(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.base == b.base and a.emitter == b.emitter:
            if a.base == a.collector or b.base == b.collector:
                n += 1
    return n


def motif_diff_pair_mos(devs, deg):
    n = 0
    for a, b in itertools.combinations(_mos(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.source == b.source and a.source != GROUND and a.gate != b.gate:
            n += 1
    return n


def motif_diff_pair_bjt(devs, deg):
    n = 0
    for a, b in itertools.combinations(_bjt(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.emitter == b.emitter and a.emitter != GROUND and a.base != b.base:
            n += 1
    return n


def motif_cascode_mos(devs, deg):
    n = 0
    for a, b in itertools.permutations(_mos(devs), 2):
        if not _same_polarity(a, b):
            continue
        shared = a.source
        if shared == b.drain and shared != GROUND and len(deg.get(shared, [])) == 2:
            n += 1
    return n


def motif_cascode_bjt(devs, deg):
    n = 0
    for a, b in itertools.permutations(_bjt(devs), 2):
        if not _same_polarity(a, b):
            continue
        shared = a.emitter
        if shared == b.collector and shared != GROUND and len(deg.get(shared, [])) == 2:
            n += 1
    return n


def motif_push_pull_mos(devs, deg):
    n = 0
    for a, b in itertools.product(_mos(devs), _mos(devs)):
        if a.is_nmos() and b.is_pmos():
            if (a.drain == b.drain and a.drain != GROUND) or \
               (a.source == b.source and a.source != GROUND):
                n += 1
    return n


def motif_push_pull_bjt(devs, deg):
    n = 0
    for a, b in itertools.product(_bjt(devs), _bjt(devs)):
        if a.is_npn() and b.is_pnp():
            if a.emitter == b.emitter and a.emitter != GROUND:
                n += 1
    return n


def motif_darlington(devs, deg):
    n = 0
    for a, b in itertools.permutations(_bjt(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.emitter == b.base and a.collector == b.collector:
            n += 1
    return n


def motif_cross_coupled_mos(devs, deg):
    n = 0
    for a, b in itertools.combinations(_mos(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.gate == b.drain and b.gate == a.drain and a.gate != b.gate:
            n += 1
    return n


def motif_parallel_mos(devs, deg):
    n = 0
    for a, b in itertools.combinations(_mos(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.gate == b.gate and a.drain == b.drain and a.source == b.source:
            n += 1
    return n


def motif_parallel_bjt(devs, deg):
    n = 0
    for a, b in itertools.combinations(_bjt(devs), 2):
        if not _same_polarity(a, b):
            continue
        if a.base == b.base and a.collector == b.collector and a.emitter == b.emitter:
            n += 1
    return n


MOTIFS = {
    "diode_connected_mos": motif_diode_connected_mos,
    "diode_connected_bjt": motif_diode_connected_bjt,
    "cmos_inverter": motif_cmos_inverter,
    "cmos_tgate": motif_cmos_tgate,
    "current_mirror_mos": motif_current_mirror_mos,
    "current_mirror_bjt": motif_current_mirror_bjt,
    "diff_pair_mos": motif_diff_pair_mos,
    "diff_pair_bjt": motif_diff_pair_bjt,
    "cascode_mos": motif_cascode_mos,
    "cascode_bjt": motif_cascode_bjt,
    "push_pull_mos": motif_push_pull_mos,
    "push_pull_bjt": motif_push_pull_bjt,
    "darlington": motif_darlington,
    "cross_coupled_mos": motif_cross_coupled_mos,
    "parallel_mos": motif_parallel_mos,
    "parallel_bjt": motif_parallel_bjt,
}


# ----------------------------------------------------------------------------
# Assertion evaluation
# ----------------------------------------------------------------------------

TWO_TERMINAL = "RCLDVI"


def _pin_orders(device, labels):
    """Return pin bindings in SPICE order, with reversible passive terminals."""
    args = device.raw.split()[1:]
    pins = device.nets
    if device.dtype in "EG" and len(labels) > 2:
        if args[2] == "POLY(2)":
            pins = args[:2] + args[3:7]
        else:
            pins = args[:4]
    elif device.dtype in "FH" and len(labels) == 3:
        pins = args[:2] + ["@" + args[2]]
    elif device.dtype == "V" and len(labels) == 3:
        pins = pins + ["@" + device.name]
    elif device.dtype == "S" and len(labels) == 4:
        pins = args[:4]
    if len(labels) != len(pins):
        return ()
    if device.dtype in "RCL" and pins[0] != pins[1]:
        return (pins, pins[::-1])
    return (pins,)


def matches_topology(rows, devices, closed_nodes=()):
    """Match distinct instances and distinct symbolic nets, allowing extra devices.

    Each row is a device class followed by symbolic pins. Repeated symbols
    require the same net. Literal 0 requires SPICE ground. An @ symbol binds
    an instance reference for F/H sources. A V/PWL or V/SIN row constrains
    the waveform of that particular branch. closed_nodes names internal nets
    that must have no incident devices outside this same matched subgraph.
    """
    candidates = []
    for row in rows:
        token, *labels = row.split()
        kind, _, waveform = token.partition("/")
        choices = []
        for device in devices:
            unspecified_polarity = not device.model_type and (
                (device.dtype == "M" and kind in ("NMOS", "PMOS"))
                or (device.dtype == "Q" and kind in ("NPN", "PNP")))
            if not (device.matches(kind) or unspecified_polarity):
                continue
            if waveform and not eval_assertion(
                    {"check": "source_kind", "kind": waveform}, [device], {}, "")[0]:
                continue
            for pins in _pin_orders(device, labels):
                binding = dict(zip(labels, pins))
                if (len(set(binding.values())) == len(binding)
                        and all(binding[k] == v and (k != "0" or v == "0")
                                and k.startswith("@") == v.startswith("@")
                                for k, v in zip(labels, pins))):
                    choices.append((device, binding))
        if not choices:
            return False
        candidates.append(choices)
    labels_in_rows = {label for row in rows for label in row.split()[1:]}
    if not set(closed_nodes) <= labels_in_rows:
        raise ValueError("closed_nodes must name nodes in the topology branches")
    candidates.sort(key=len)
    incidence = net_degree_map(devices)

    def search(index, assigned, used):
        if index == len(candidates):
            return all(set(incidence.get(assigned[label], ())) <= used
                       for label in closed_nodes)
        for device, binding in candidates[index]:
            if device in used:
                continue
            merged = {**assigned, **binding}
            if (all(merged[k] == v for k, v in assigned.items())
                    and len(set(merged.values())) == len(merged)
                    and search(index + 1, merged, used | {device})):
                return True
        return False

    return bool(rows) and search(0, {}, set())


def eval_assertion(a, devs, deg, raw_text):
    """Return (passed: bool, detail: str)."""
    check = a["check"]

    if check == "topology":
        closed = a.get("closed_nodes", ())
        detail = "topology: " + ", ".join(a["branches"])
        if closed:
            detail += "; no extra branches at " + ", ".join(closed)
        return matches_topology(a["branches"], devs, closed), detail

    if check == "lc_ladder":
        return lc_ladder(devs, a.get("order"), a.get("series_start_load", False)), (
            "complete low-pass LC ladder section; order=" + str(a.get("order", "odd")))

    if check == "closed_network":
        return closed_network(devs, a["minimum"]), "required branches participate in closed paths in one signal network"

    if check == "multi_loop_network":
        # Keep only branches on closed loops (exclude dangling sources and
        # bridges). Then require one signal-connected network, not separate
        # circuits that happen to share ground. Parallel branches stay distinct.
        required = a["minimum"]
        branches = {d for d in devs if d.dtype in required and len(set(d.nets)) == 2}
        cyclic = set()
        for edge in branches:
            reached = {edge.nets[0]}
            frontier = list(reached)
            while frontier:
                net = frontier.pop()
                for other in branches - {edge}:
                    if net in other.nets:
                        for neighbor in set(other.nets) - reached:
                            reached.add(neighbor)
                            frontier.append(neighbor)
            if edge.nets[1] in reached:
                cyclic.add(edge)
        while cyclic:
            component = {cyclic.pop()}
            frontier = list(component)
            while frontier:
                edge = frontier.pop()
                joined = {d for d in cyclic
                          if (set(d.nets) & set(edge.nets)) - {GROUND}}
                cyclic.difference_update(joined)
                component.update(joined)
                frontier.extend(joined)
            nets = {net for d in component for net in d.nets}
            rank = len(component) - len(nets) + 1
            # An ideal-voltage-source-only loop is overconstrained (or
            # redundant for specially chosen values). It must not manufacture
            # an extra independent resistive loop. No numeric sizing is used.
            parent = {net: net for net in nets}

            def find(net):
                while parent[net] != net:
                    net = parent[net]
                return net

            source_loop = False
            for source in (d for d in component if d.dtype == "V"):
                left, right = (find(net) for net in source.nets)
                if left == right:
                    source_loop = True
                    break
                parent[left] = right
            if source_loop:
                continue
            if (rank >= a.get("min_loops", 2)
                    and all(sum(d.dtype == kind for d in component) >= n
                            for kind, n in required.items())):
                return True, "connected closed-loop network; independent loops=%d" % rank
        return False, "missing connected closed-loop network with required devices"

    if check == "connected_network":
        # Use signal nets for traversal. Independent circuits sharing only
        # global ground must not satisfy a multi-input network requirement.
        required = a["minimum"]
        pending = {d for d in devs if d.dtype in required and len(set(d.nets)) == 2}
        while pending:
            component = {pending.pop()}
            frontier = list(component)
            while frontier:
                device = frontier.pop()
                for net in set(device.nets) - {GROUND}:
                    joined = pending.intersection(deg[net])
                    pending.difference_update(joined)
                    component.update(joined)
                    frontier.extend(joined)
            if all(sum(d.dtype == cls for d in component) >= n
                   for cls, n in required.items()):
                return True, "required devices form a connected signal network"
        return False, "required devices do not form a connected signal network"

    if check == "coupled_inductors":
        inductors = {d.name: d for d in devs if d.dtype == "L" and len(set(d.nets)) == 2}
        for d in devs:
            if d.dtype == "K":
                left, right = d.raw.split()[1:3]
                if left != right and left in inductors and right in inductors:
                    return True, "coupling references two distinct windings"
        return False, "missing coupling between two distinct windings"

    if check == "count":
        cls = a["device"]
        n = sum(1 for d in devs if d.matches(cls))
        lo, hi = a.get("min", 0), a.get("max", 10 ** 9)
        return lo <= n <= hi, "count(%s)=%d, want [%s,%s]" % (
            cls, n, a.get("min", "-"), a.get("max", "-"))

    if check == "motif":
        n = MOTIFS[a["name"]](devs, deg)
        lo, hi = a.get("min", 1), a.get("max", 10 ** 9)
        return lo <= n <= hi, "motif(%s)=%d, want >=%d" % (a["name"], n, lo)

    if check == "series":
        ca, cb = a["a"], a["b"]
        for net, terms in deg.items():
            if net == GROUND or len(terms) != 2:
                continue
            d1, d2 = terms
            if d1 is d2:
                continue
            if (d1.matches(ca) and d2.matches(cb)) or (d1.matches(cb) and d2.matches(ca)):
                return True, "series(%s,%s) found at net %s" % (ca, cb, net)
        return False, "series(%s,%s) not found" % (ca, cb)

    if check == "parallel":
        ca, cb = a["a"], a["b"]
        cands_a = [d for d in devs if d.matches(ca) and d.dtype in TWO_TERMINAL]
        cands_b = [d for d in devs if d.matches(cb) and d.dtype in TWO_TERMINAL]
        for d1 in cands_a:
            for d2 in cands_b:
                if d1 is d2:
                    continue
                if set(d1.nets) == set(d2.nets) and len(set(d1.nets)) == 2:
                    return True, "parallel(%s,%s): %s || %s" % (ca, cb, d1.name, d2.name)
        return False, "parallel(%s,%s) not found" % (ca, cb)

    if check == "grounded":
        cls = a["device"]
        n = sum(1 for d in devs if d.matches(cls) and GROUND in d.nets)
        lo, hi = a.get("min", 1), a.get("max", 10 ** 9)
        return lo <= n <= hi, "grounded(%s)=%d, want [%s,%s]" % (
            cls, n, a.get("min", "-"), a.get("max", "-"))

    if check == "ungrounded":
        cls = a["device"]
        n = sum(1 for d in devs if d.matches(cls) and GROUND not in d.nets)
        lo, hi = a.get("min", 1), a.get("max", 10 ** 9)
        return lo <= n <= hi, "ungrounded(%s)=%d, want [%s,%s]" % (
            cls, n, a.get("min", "-"), a.get("max", "-"))

    if check == "all_nets_degree":
        v = a["value"]
        bad = {net: len(t) for net, t in deg.items() if len(t) != v}
        return not bad, "all_nets_degree(%d)%s" % (
            v, "" if not bad else " violated: %s" % bad)

    if check == "source_kind":
        kind = a["kind"].upper()
        for d in devs:
            if d.dtype in "VI" and re.search(
                    r"(?<![A-Z0-9_])" + (r"SIN(?:E)?" if kind in ("SIN", "SINE") else re.escape(kind))
                    + r"(?=\s|\(|$)", " ".join(d.raw.split()[3:])):
                return True, "source_kind(%s) in %s" % (kind, d.name)
        return False, "source_kind(%s) not found" % kind

    if check == "any":
        details = []
        for sub in a["of"]:
            ok, det = eval_assertion(sub, devs, deg, raw_text)
            details.append(det)
            if ok:
                return True, "any: satisfied via [%s]" % det
        return False, "any: none satisfied (%s)" % "; ".join(details)

    raise ValueError("unknown check type: %s" % check)


def verify(netlist_text, assertions):
    """Verify a netlist against a list of assertions.

    Returns (all_passed, results) where results is a list of
    (assertion, passed, detail).
    """
    try:
        devs = parse_netlist(netlist_text)
    except NetlistError as exc:
        return False, [({'check': 'parse'}, False, str(exc))]
    deg = net_degree_map(devs)
    results = []
    for a in assertions:
        ok, detail = eval_assertion(a, devs, deg, netlist_text)
        results.append((a, ok, detail))
    return all(r[1] for r in results), results


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def _load_testset(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", default=DEFAULT_TESTSET,
                    help="path to assertion JSON (default: cktbench100_with_assertions.json)")
    ap.add_argument("--id", type=int, help="test case id whose assertions to use")
    ap.add_argument("--netlist", help="netlist file to verify (default: stdin)")
    ap.add_argument("--self-test", action="store_true",
                    help="verify every ground truth against its own assertions")
    ap.add_argument("-q", "--quiet", action="store_true",
                    help="only print the final verdict")
    args = ap.parse_args()

    data = _load_testset(args.testset)
    by_id = {item["id"]: item for item in data}

    if args.self_test:
        failures = 0
        for item in data:
            ok, results = verify(item["ground_truth"], item.get("assertions", []))
            if not ok:
                failures += 1
                print("FAIL id=%d: %s" % (item["id"], item["prompt"][:70]))
                for a, passed, detail in results:
                    if not passed:
                        print("   x %s" % detail)
        print("\nSelf-test: %d/%d ground truths pass their assertions."
              % (len(data) - failures, len(data)))
        sys.exit(1 if failures else 0)

    if args.id is None:
        ap.error("--id is required unless --self-test is given")
    if args.id not in by_id:
        ap.error("id %d not found in %s" % (args.id, args.testset))

    if args.netlist:
        with open(args.netlist, encoding="utf-8") as f:
            text = f.read()
    else:
        text = sys.stdin.read()

    item = by_id[args.id]
    ok, results = verify(text, item.get("assertions", []))
    if not args.quiet:
        print("Prompt: %s" % item["prompt"])
        for note in parsing_diagnostics(text):
            print(" NOTE %s" % note)
        for a, passed, detail in results:
            print(" %s %s" % ("PASS" if passed else "FAIL", detail))
    print("VERDICT: %s" % ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
