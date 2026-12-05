"""Graph checks on parsed device identities, independent of numeric sizing."""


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
