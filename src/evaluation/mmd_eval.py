
import os
import re
import argparse
import numpy as np
import networkx as nx
from scipy.stats import spearmanr
from typing import List, Dict, Set

def clean_netlist_topology(netlist_text: str) -> str:
    """
    Strictly filters netlist to topology only.
    - Removes Title Line (Line 0)
    - Removes Comments (*, ;, $)
    - Removes Commands (starts with .)
    - Strips values, models, and parameters.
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
        # SPICE components usually start with a letter and are followed by nodes
        # Title lines usually don't follow the <Name> <Node1> <Node2>... pattern
        if first_char not in 'RCLVMQXEFGHDIB':
            continue
        
        # Must have at least name and two nodes (or name + nodes for X)
        if len(tokens) < 3 and first_char != 'X':
            continue
            
        # Specific filtering to strip values/models
        if first_char in 'RCLVIBD':
            # Name n1 n2. Keep 3 tokens.
            cleaned_lines.append(" ".join(tokens[:3]))
        elif first_char == 'M':
            # Name d g s b. Keep 5 tokens.
            cleaned_lines.append(" ".join(tokens[:5]))
        elif first_char in 'QJ':
            # Name c b e. Keep 4 tokens.
            cleaned_lines.append(" ".join(tokens[:4]))
        else:
            # For X or others, keep all tokens that aren't parameters (contain '=')
            filt = [t for t in tokens if '=' not in t]
            if len(filt) >= 2:
                cleaned_lines.append(" ".join(filt))
                
    return "\n".join(cleaned_lines)

def netlist_to_graph(netlist_text: str) -> nx.Graph:
    """
    Converts a cleaned netlist text to a NetworkX undirected graph.
    Disconnected nodes are handled. Ground (0) is a normal node.
    """
    G = nx.Graph()
    lines = netlist_text.split('\n')
    
    for line in lines:
        tokens = line.split()
        if not tokens:
            continue
            
        # tokens[0] is device name
        # tokens[1:] are nodes (and potentially subname for X)
        nodes = tokens[1:]
        
        if not nodes:
            continue
            
        # Create a clique between all nodes on this device
        # (e.g., R1 1 2 -> edge 1-2. M1 1 2 3 0 -> edges 1-2, 1-3, 1-0, 2-3, 2-0, 3-0)
        # This ensures the electrical connectivity is captured topologically.
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                G.add_edge(nodes[i], nodes[j])
                
    return G

def get_graph_stats(G: nx.Graph) -> Dict[str, np.ndarray]:
    """
    Computes topological statistics for a graph.
    Returns counts/distributions.
    """
    if G.number_of_nodes() == 0:
        return {"degree": np.array([0]), "clustering": np.array([0])}
        
    # Degree Distribution
    degrees = [d for n, d in G.degree()]
    deg_hist, _ = np.histogram(degrees, bins=range(max(degrees)+2) if degrees else [0,1])
    
    # Average Clustering
    # For MMD, we might want a distribution or just a scalar.
    # Usually we compare distributions.
    try:
        clustering = list(nx.clustering(G).values())
    except:
        clustering = [0]
    clust_hist, _ = np.histogram(clustering, bins=np.linspace(0, 1, 11))
    
    return {
        "degree": deg_hist,
        "clustering": clust_hist
    }

def gaussian_kernel(x, y, sigma=1.0):
    """
    Compute Gaussian kernel between two histograms/vectors.
    """
    # Ensure same length for subtraction
    max_len = max(len(x), len(y))
    x_pad = np.pad(x, (0, max_len - len(x)))
    y_pad = np.pad(y, (0, max_len - len(y)))
    
    dist_sq = np.sum((x_pad - y_pad) ** 2)
    return np.exp(-dist_sq / (2 * sigma ** 2))

def compute_mmd(stats1: List[np.ndarray], stats2: List[np.ndarray], sigma=1.0) -> float:
    """
    Computes MMD between two sets of samples using the specified kernel.
    MMD^2 = 1/m^2 sum(k(xi, xj)) + 1/n^2 sum(k(yi, yj)) - 2/mn sum(k(xi, yj))
    """
    m = len(stats1)
    n = len(stats2)
    
    if m == 0 or n == 0:
        return 0.0
        
    k_xx = 0
    for i in range(m):
        for j in range(m):
            k_xx += gaussian_kernel(stats1[i], stats1[j], sigma)
    k_xx /= (m * m)
    
    k_yy = 0
    for i in range(n):
        for j in range(n):
            k_yy += gaussian_kernel(stats2[i], stats2[j], sigma)
    k_yy /= (n * n)
    
    k_xy = 0
    for i in range(m):
        for j in range(n):
            k = gaussian_kernel(stats1[i], stats2[j], sigma)
            # print(f"DEBUG: k_xy[{i}][{j}] = {k}")
            k_xy += k
    k_xy /= (m * n)
    
    mmd_sq = k_xx + k_yy - 2 * k_xy
    return np.sqrt(max(0, mmd_sq))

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
            
        # Extract Predicted
        pred_match = re.search(r'Predicted Netlist:\n(.*?)(?=\n\nGround Truth:|\Z)', block, re.DOTALL)
        # Extract Ground Truth
        gt_match = re.search(r'Ground Truth:\n(.*?)(?=\n={40,}|$)', block, re.DOTALL)
        
        if pred_match and gt_match:
            pred_txt = pred_match.group(1).strip()
            gt_txt = gt_match.group(1).strip()
            
            # Clean and convert
            pred_clean = clean_netlist_topology(pred_txt)
            gt_clean = clean_netlist_topology(gt_txt)
            
            pairs.append({
                "pred": netlist_to_graph(pred_clean),
                "gt": netlist_to_graph(gt_clean)
            })
            
    return pairs

def main():
    parser = argparse.ArgumentParser(description="Evaluate MMD between Predicted and Ground Truth netlists.")
    parser.add_argument("eval_file", type=str, help="Path to evaluation text file")
    parser.add_argument("--sigma", type=float, default=2.0, help="Sigma for Gaussian kernel")
    args = parser.parse_args()
    
    if not os.path.exists(args.eval_file):
        print(f"Error: File {args.eval_file} not found.")
        return

    print(f"Parsing {args.eval_file}...")
    pairs = parse_eval_file(args.eval_file)
    print(f"Found {len(pairs)} circuit pairs.")
    
    if not pairs:
        print("No valid pairs found.")
        return
        
    pred_degree_stats = []
    gt_degree_stats = []
    pred_cluster_stats = []
    gt_cluster_stats = []
    
    for pair in pairs:
        s_pred = get_graph_stats(pair['pred'])
        s_gt = get_graph_stats(pair['gt'])
        
        pred_degree_stats.append(s_pred['degree'])
        gt_degree_stats.append(s_gt['degree'])
        pred_cluster_stats.append(s_pred['clustering'])
        gt_cluster_stats.append(s_gt['clustering'])
        
    # Compute MMD
    mmd_degree = compute_mmd(pred_degree_stats, gt_degree_stats, sigma=args.sigma)
    mmd_cluster = compute_mmd(pred_cluster_stats, gt_cluster_stats, sigma=args.sigma)
    
    print("\n" + "="*40)
    print("MMD Evaluation Results")
    print("="*40)
    print(f"MMD (Degree Distribution):      {mmd_degree:.6f}")
    print(f"MMD (Clustering Coefficient): {mmd_cluster:.6f}")
    print(f"Combined MMD (Average):       {(mmd_degree + mmd_cluster)/2:.6f}")
    print("="*40)
    print("Note: Lower is better (0.0 means identical topology distributions).")

if __name__ == "__main__":
    main()
