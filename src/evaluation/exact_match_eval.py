
import os
import re
import argparse
import networkx as nx
from typing import List, Dict

# Reuse the cleaning and graph building logic from mmd_eval for consistency
def clean_netlist_topology(netlist_text: str) -> str:
    """
    Strictly filters netlist to topology only.
    """
    lines = [l.strip() for l in netlist_text.strip().split('\n')]
    if not lines:
        return ""
        
    cleaned_lines = []
    
    for i, line in enumerate(lines):
        if not line or line.startswith('*') or line.startswith(';') or line.startswith('$'):
            continue
            
        if line.startswith('.'):
            continue
            
        # Strip inline comments
        line = re.split(r'[;$]', line)[0].strip()
        tokens = line.split()
        if not tokens:
            continue
            
        name = tokens[0]
        first_char = name[0].upper()
        
        # Heuristic to detect if it's a component or a Title/Description line
        if first_char not in 'RCLVMQXEFGHDIB':
            continue
        
        if len(tokens) < 3 and first_char != 'X':
            continue
            
        # Specific filtering to strip values/models
        if first_char in 'RCLVIBD':
            cleaned_lines.append(" ".join(tokens[:3]))
        elif first_char == 'M':
            cleaned_lines.append(" ".join(tokens[:5]))
        elif first_char in 'QJ':
            cleaned_lines.append(" ".join(tokens[:4]))
        else:
            filt = [t for t in tokens if '=' not in t]
            if len(filt) >= 2:
                cleaned_lines.append(" ".join(filt))
                
    return "\n".join(cleaned_lines)

def netlist_to_graph(netlist_text: str) -> nx.Graph:
    """
    Converts a cleaned netlist text to a NetworkX undirected graph.
    """
    G = nx.Graph()
    lines = netlist_text.split('\n')
    
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
        nodes = tokens[1:]
        if not nodes:
            continue
            
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                G.add_edge(nodes[i], nodes[j])
                
    return G

def parse_eval_file(file_path: str) -> List[Dict[str, nx.Graph]]:
    """
    Parses the eval.txt format into a list of pairs (pred_graph, gt_graph).
    """
    pairs = []
    with open(file_path, 'r') as f:
        content = f.read()
        
    blocks = re.split(r'={40,}', content)
    
    for block in blocks:
        if "Predicted Netlist:" not in block or "Ground Truth:" not in block:
            continue
            
        pred_match = re.search(r'Predicted Netlist:\n(.*?)(?=\n\nGround Truth:|\Z)', block, re.DOTALL)
        gt_match = re.search(r'Ground Truth:\n(.*?)(?=\n={40,}|$)', block, re.DOTALL)
        
        if pred_match and gt_match:
            pred_txt = pred_match.group(1).strip()
            gt_txt = gt_match.group(1).strip()
            
            pred_clean = clean_netlist_topology(pred_txt)
            gt_clean = clean_netlist_topology(gt_txt)
            
            pairs.append({
                "pred": netlist_to_graph(pred_clean),
                "gt": netlist_to_graph(gt_clean)
            })
            
    return pairs

def main():
    parser = argparse.ArgumentParser(description="Evaluate Exact Topological Matches between Predicted and Ground Truth netlists.")
    parser.add_argument("eval_file", type=str, help="Path to evaluation text file")
    args = parser.parse_args()
    
    if not os.path.exists(args.eval_file):
        print(f"Error: File {args.eval_file} not found.")
        return

    print(f"Parsing {args.eval_file}...")
    pairs = parse_eval_file(args.eval_file)
    total_pairs = len(pairs)
    print(f"Found {total_pairs} circuit pairs.")
    
    if not pairs:
        print("No valid pairs found.")
        return
    
    exact_matches = 0
    for pair in pairs:
        try:
            if nx.is_isomorphic(pair['pred'], pair['gt']):
                exact_matches += 1
        except Exception as e:
            print(f"Error checking isomorphism: {e}")
            
    percentage = (exact_matches / total_pairs) * 100 if total_pairs > 0 else 0
    
    print("\n" + "="*40)
    print("Exact Match Evaluation Results")
    print("="*40)
    print(f"Total Circuit Pairs Evaluated:   {total_pairs}")
    print(f"Exact Topological Matches:       {exact_matches}")
    print(f"Exact Match Percentage:          {percentage:.2f}%")
    print("="*40)
    print("Note: This ignores node names, values, and model names.")

if __name__ == "__main__":
    main()
