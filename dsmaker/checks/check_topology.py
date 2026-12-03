"""
Script to check the topology of netlists in ckt_dataset.
Checks for:
1. Graph connectivity (is the circuit one connected component?)
2. Dangling nodes (nodes with degree 1, excluding potential ground/global nodes if we decide to be lenient, but strictly a valid circuit shouldn't have them).

Usage:
    python check_topology.py [dataset_root]
"""

import os
import argparse
import glob
from pathlib import Path
import networkx as nx
import sys

def parse_netlist(filepath):
    """
    Parses a SPICE netlist file and returns a networkx Graph.
    Nodes are circuit nodes, Edges represent components connecting them.
    """
    G = nx.Graph()
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Skip empty lines and comments
    # SPICE rules: 
    # - First line is title (we might skip or keep, but it's not a component)
    # - Comments start with *
    # - Continuation lines start with + (need to handle this if present, 
    #   but dataset seems to have one component per line mostly. 
    #   We will implement basic continuation handling just in case).
    
    clean_lines = []
    # Simple continuation handling
    current_line = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('*'):
            continue
        
        if line.startswith('+'):
            current_line += " " + line[1:].strip()
        else:
            if current_line:
                clean_lines.append(current_line)
            current_line = line
    if current_line:
        clean_lines.append(current_line)

    # Remove title line (first line)
    if clean_lines:
        clean_lines = clean_lines[1:]

    for line in clean_lines:
        parts = line.split()
        if not parts:
            continue
        
        comp_name = parts[0]
        # Check component type based on first letter
        first_char = comp_name[0].upper()
        
        nodes = []
        
        # 2-terminal components
        if first_char in ['R', 'L', 'C', 'D', 'V', 'I', 'W']:
            if len(parts) >= 3:
                nodes = parts[1:3]
        
        # 4-terminal Switch (S) using voltage control
        # Sname N+ N- NC+ NC- ModelName
        elif first_char == 'S':
             if len(parts) >= 5:
                nodes = parts[1:5]

        # 3 or 4-terminal components (BJT, JFET, MOSFET, MESFET)
        elif first_char in ['Q', 'J', 'Z', 'M']:
            # MOSFETs can be 4 terminals. BJTs usually 3. 
            # We take first 3 definitively. 4th might be model or node. 
            # Heuristic: usually N1 N2 N3 [N4] ModelName ...
            # If we just grab all tokens that look like integers/nodes until we hit a string that likely model?
            # Provided netlists seem to use integer nodes.
            # Let's try to grab up to 4, checking if they are digits.
            # Actually, standard SPICE:
            # Qname C B E [S] ModelName
            # Mname D G S B ModelName
            # Safe bet: take first 3. If 4th is a number, take it too.
            if len(parts) >= 4:
                nodes = parts[1:4]
                if len(parts) >= 5 and parts[4].replace('0', '').isdigit(): # Simple integer check
                     nodes.append(parts[4])
        
        # 4-terminal sources (VCVS - E, VCCS - G)
        elif first_char in ['E', 'G']:
             if len(parts) >= 5:
                nodes = parts[1:5]
        
        # 2-terminal controlled sources (CCCS - F, CCVS - H)
        # Syntax: Fname N+ N- Vname Gain
        elif first_char in ['F', 'H']:
             if len(parts) >= 3:
                nodes = parts[1:3]
        
        # Subcircuits
        elif first_char == 'X':
            # Syntax: Xname N1 ... NN SubcktName
            # Heuristic: The last token is the model/subckt name.
            # Everything in between are nodes.
            if len(parts) >= 3:
                nodes = parts[1:-1]
        
        # .subckt definition start/end - we are Parsing FLAT netlists typically, 
        # but if there are .subckt definitions inside, we should probably treat them carefully.
        # The prompt said "check if the netlist is a valid netlist topology".
        # If the file contains .subckt definitions, we might be validating the top level OR the subckts.
        # For now, let's treat .subckt lines as non-components.
        elif comp_name.lower().startswith('.'):
            continue
            
        # Add edges
        # We add edges between strict pairs? Or a clique?
        # Physical reality: they are all connected to the component.
        # Graph theoretic checks usually check if all nodes are in the same component.
        # So it doesn't matter if we add a clique or a star or a path, as long as they are connected.
        # Star topology is safest: connect all nodes to the first node.
        if len(nodes) > 1:
            base_node = nodes[0]
            for other_node in nodes[1:]:
                G.add_edge(base_node, other_node, name=comp_name)
        elif len(nodes) == 1:
            # Component with 1 node? (e.g. dangling wire representation?)
            # Add node to ensure it exists in graph
            G.add_node(nodes[0])

    return G

def check_topology(filepath):
    try:
        G = parse_netlist(filepath)
    except Exception as e:
        return False, f"Parse Error: {e}"

    if len(G.nodes) == 0:
        return False, "Empty Graph"

    # 1. Connectivity
    if not nx.is_connected(G):
        # Allow multiple components if they are just floating voltage sources defined but not connected?
        # Strict check: Must be connected.
        return False, f"Disconnected Graph ({nx.number_connected_components(G)} components)"

    # 2. Dangling nodes (Degree 1)
    # real circuits shouldn't have dangling nodes.
    # Exception: Maybe ground? But ground usually connected to multiple things.
    # Let's list them.
    dangling = [n for n, d in G.degree() if d == 1]
    if dangling:
        return False, f"Dangling (floating) nodes found: {dangling}"

    return True, "OK"

def main():
    parser = argparse.ArgumentParser(description="Check netlist topology validity.")
    parser.add_argument("--data_root", default="ckt_dataset/netlists")
    parser.add_argument("--subset", type=int, default=0, help="Number of files to check (0 for all)")
    args = parser.parse_args()

    root = Path(args.data_root)
    # Support recursive search if needed, but structure `ckt_dataset/netlists` or `ckt_dataset/netlists/train`
    # Let's look in all subdirs
    files = sorted(glob.glob(str(root / "**/*.cir"), recursive=True))
    
    if not files:
        print(f"No .cir files found in {root}")
        return

    print(f"Found {len(files)} files.")
    if args.subset > 0:
        files = files[:args.subset]
        print(f"Checking first {len(files)} files...")

    valid_count = 0
    invalid_count = 0
    
    results = []

    for fpath in files:
        is_valid, reason = check_topology(fpath)
        if is_valid:
            valid_count += 1
        else:
            invalid_count += 1
            print(f"[INVALID] {os.path.basename(fpath)}: {reason}")
            results.append((fpath, reason))

    print("-" * 40)
    print(f"Total checked: {len(files)}")
    print(f"Valid: {valid_count}")
    print(f"Invalid: {invalid_count}")

    if invalid_count > 0:
        # Save report
        with open("topology_check_report.txt", "w") as f:
            for path, reason in results:
                f.write(f"{path}: {reason}\n")
        print("Detailed report saved to topology_check_report.txt")

if __name__ == "__main__":
    main()
