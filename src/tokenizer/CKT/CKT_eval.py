"""
Evaluation script for the CKT Tokenizer.
2025, Touhidul Islam
University of Florida
----

# Manual check prompt:
I will give you a list of raw circuit and reconstructed circuit. for each case check whether the original and reconstructed netlist matches topologicallyl. only check topology nothing else.

usage for test set: 
python src/tokenizer/CKT/CKT_eval.py \
    --input data/circuitbench100/test_set.json \
    --vocab_dir src/tokenizer/CKT/vocab_8000

usage for single file:
python src/tokenizer/CKT/CKT_eval.py \
    --input data/ckt_dataset/netlists/ckt_99942295.cir \
    --vocab_dir outputs/checkpoint2_2/vocab
"""

from __future__ import annotations
import sys
import os
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer.CKT.CKT import CKT

import argparse

def evaluate_files(test_files, rules_path):
    print("Running API Verification Suite...")

    # Initialize tokenizer and load rules once
    tokenizer = CKT()
    if rules_path.exists():
        tokenizer.load_rules(rules_path)
        print(f"Loaded rules from {rules_path}")
    else:
        print(f"Warning: Rules file not found at {rules_path}")
        return

    
    total_ratio = 0.0
    valid_count = 0

    for fpath in test_files:
        p = Path(fpath)
        if not p.exists():
             print(f"Skipping missing: {fpath}")
             continue
        
        print(f"\n{'='*60}")
        print(f"File: {p.name}")
        print(f"{'='*60}")

        raw_netlist = p.read_text()
        print("=== Original ===")
        print(raw_netlist.strip())
        
        from src.tokenizer.CKT.normalizer import Normalizer
        normalized = Normalizer().normalize(raw_netlist)
        print("=== Normalized ===")
        print(normalized)

        # 1. Tokenize (Netlist -> List[str])
        tokens = tokenizer.tokenize(raw_netlist)
        print("\n=== Tokens ===")
        print(tokens)
        
        # Calculate raw token count (approx)
        raw_lines = [l for l in normalized.splitlines() if l.strip()]
        raw_count = sum(len(l.split()) + 1 for l in raw_lines) + 2
        
        print(f"Compressed Token count: {len(tokens)}")
        print(f"Raw Token Count (predicted): {raw_count}")
        if raw_count > 0:
             ratio = len(tokens) / raw_count
             print(f"Compression Ratio: {ratio:.2f}x ({1.0/ratio:.2f}x reduction)")
             
             total_ratio += ratio
             valid_count += 1
             
        # 2. Detokenize (List[str] -> Netlist)
        reconstructed = tokenizer.detokenize(tokens)
        
        print("\n=== Reconstructed ===")
        print(reconstructed)

    if valid_count > 0:
        avg = total_ratio / valid_count
        print("\n" + "="*60)
        print(f"Test Set Summary ({valid_count} files)")
        print(f"Average Compression Ratio: {avg:.3f}x ({1.0/avg if avg > 0 else 0:.2f}x reduction)")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate CKT Tokenizer on Netlists.")
    parser.add_argument("--input", type=str, required=True, 
                        help="Path to a single .cir netlist OR a test_set.json file.")
    parser.add_argument("--vocab_dir", type=str, default=None, 
                        help="Directory containing rules.txt. Defaults to relative path.")
    
    args = parser.parse_args()
    
    # Resolve Vocab/Rules Path
    ROOT = Path(__file__).resolve().parents[3]
    if args.vocab_dir:
        rules_path = Path(args.vocab_dir) / "rules.txt"
    else:
        rules_path = ROOT / "src" / "tokenizer" / "CKT" / "vocab" / "rules.txt"

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    test_files = []
    
    # Handle Input Type
    if input_path.suffix == '.json':
        print(f"Loading test set from JSON: {input_path}")
        NETLIST_DIR = "data/ckt_dataset/netlists" # Default or derive?
        # Maybe derive from json path input_path.parent / "netlists" if standard structure?
        # But stick to the hardcoded/known path or maybe args.netlist_dir?
        # User prompt didn't specifying netlist dir arg, but previously used hardcoded.
        # I'll preserve the hardcoded netlist dir for now but warn if missing.
        
        with open(input_path, 'r') as f:
            data = json.load(f)
            
        for entry in data:
            cid = entry.get("id")
            if cid:
                # Assuming .cir extension based on typical dataset structure check
                p = Path(NETLIST_DIR) / f"{cid}.cir"
                test_files.append(str(p))
    else:
        # Assume single file
        test_files.append(str(input_path))

    evaluate_files(test_files, rules_path)

if __name__ == "__main__":
    main()
