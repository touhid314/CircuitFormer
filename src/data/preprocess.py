
def clean_netlist_topology(netlist_text: str) -> str:
    """
    Strips SPICE netlist to topology only.
    - Joins continuation lines (+)
    - Removes Title Line (First non-empty, non-comment line)
    - Removes Comments (*, ;, $)
    - Removes ALL Commands (starts with .)
    - Keeps ONLY valid component lines (R, C, L, V, I, D, Q, J, M, B, E, G, F, H, K, X)
    - Reduces Components to Name + Nodes:
        - R, C, L, V, I, D, B, K: Name Node1 Node2 ...
        - M: Name D G S B
        - Q, J: Name C B E
        - X: Name Nodes...
    """
    raw_lines = netlist_text.splitlines()
    if not raw_lines:
        return ""

    # 1. Join continuation lines
    joined_lines = []
    for line in raw_lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith('+') and joined_lines:
            joined_lines[-1] = joined_lines[-1] + " " + line[1:].strip()
        else:
            joined_lines.append(line)

    # 2. Identify and skip Title
    # SPICE rule: First line is title. 
    # But often people have comments at the top. 
    # We skip the very first line regardless of content to be safe.
    if joined_lines:
        joined_lines = joined_lines[1:]

    cleaned_lines = []
    valid_prefixes = set("RCLVIDQJMBEGFHKX")

    for line in joined_lines:
        # Filter comments
        if line.startswith(('*', ';', '$')):
            continue
        # Filter commands
        if line.startswith('.'):
            continue

        # Split tokens and strip inline comments
        tokens = []
        for t in line.split():
            if t.startswith((';', '$')):
                break
            tokens.append(t)
        
        if not tokens:
            continue

        name = tokens[0].upper()
        if not name or name[0] not in valid_prefixes:
            continue

        prefix = name[0]
        nodes = []

        # Logic by Device Type - Extracting only Name + Nodes
        if prefix in ('R', 'C', 'L', 'V', 'I', 'B', 'D'):
            # Name + 2 Nodes. (Value is tokens[3])
            nodes = tokens[:3]
        elif prefix == 'M':
            # Name + 4 Nodes (D G S B). (Model is tokens[5])
            nodes = tokens[:5]
        elif prefix in ('Q', 'J'):
            # Name + 3 or 4 Nodes. 
            # Substrate node is optional but topological.
            # Heuristic: If 5th token doesn't look like a param (no =), it might be 4th node.
            # But most often it's model. 
            # Strict topology usually assumes Name + 3 Nodes for BJT/JFET.
            nodes = tokens[:4]
        elif prefix in ('E', 'G'):
            # Name + 4 Nodes (P+ P- C+ C-)
            nodes = tokens[:5]
        elif prefix in ('F', 'H', 'W'):
            # Name + 2 Nodes + Control Source
            nodes = tokens[:4]
        elif prefix == 'K':
            # Name + L1 + L2 + Coupling (strip coupling)
            nodes = tokens[:3]
        elif prefix == 'X':
            # Name + Nodes... + SubcktName.
            # We strip parameters (anything with =) AND the subckt name (last token).
            filt = [t for t in tokens if '=' not in t]
            if len(filt) > 2: # At least Name + 1 Node + SubcktName
                nodes = filt[:-1] # Strip SubcktName
            else:
                nodes = filt # Fallback
        else:
            # Fallback for others: Strip everything that looks like a parameter
            nodes = [t for t in tokens if '=' not in t]

        if nodes:
            cleaned_lines.append(" ".join([t.upper() for t in nodes]))

    return "\n".join(cleaned_lines)

if __name__ == "__main__":
    # Test
    sample = """* Title Line
R1 n1 n2 10k
M1 d g s b nmos w=1 l=1
X1 in out vdd vss my_opamp
K1 L1 L2 0.99
.model nmos nmos level=1
.tran 1n 100n
* Comment
.ends"""
    print("Original:")
    print(sample)
    print("\nCleaned:")
    print(clean_netlist_topology(sample))
