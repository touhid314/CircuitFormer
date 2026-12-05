import sys
import json
from pathlib import Path

# Add src to path
sys.path.append('src')
try:
    from tokenizer.CKT.CKT import CKT
    from tokenizer.CKT.normalizer import Normalizer
except ImportError:
    print("Error: Could not import CKT module. Run from project root.")
    sys.exit(1)

def count_tokens(vocab_dir):
    json_path = Path("data/circuitbench100/assertions/cktbench100_with_assertions.json")
    rules_path = Path(vocab_dir) / "rules.txt"
    
    if not json_path.exists():
        print(f"Error: {json_path} not found.")
        return None
        
    if not rules_path.exists():
        # Fallback for vocab_94_norules
        if "norules" in vocab_dir.name:
             # CKT with empty rules
             ckt = CKT(rules_path=None) 
        else:
             print(f"Warning: {rules_path} not found in {vocab_dir}, skipping.")
             return None
    else:
        ckt = CKT(rules_path=str(rules_path))
    
    try:
        data = json.loads(json_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError:
        return None

    total_tokens = 0
    total_chars = 0
    
    for entry in data:
        ground_truth = entry.get("ground_truth", "")
        if not ground_truth: continue
        
        tokens = ckt.tokenize(ground_truth)
        total_tokens += len(tokens)
        total_chars += len(ground_truth)
        
    return total_tokens, total_chars

def main():
    base_dir = Path("src/tokenizer/CKT")
    
    # Define target vocabs order
    target_vocabs = [
        "vocab_94_norules",
        "vocab_128", 
        "vocab_256",
        "vocab_512",
        "vocab_1024",
        "vocab_4096_arity4",
        "vocab_4096_arity6",
        "vocab_8000"
    ]
    
    # Also find others if any
    all_vocabs = sorted([d.name for d in base_dir.iterdir() if d.is_dir() and d.name.startswith("vocab_")])
    
    # Prioritize targets, then others
    vocabs_to_run = []
    seen = set()
    
    for v in target_vocabs:
        if v in all_vocabs:
            vocabs_to_run.append(v)
            seen.add(v)
            
    for v in all_vocabs:
        if v not in seen:
            vocabs_to_run.append(v)
            
    print(f"{'Vocab':<30} | {'Total Tokens':<15} | {'Comp. Ratio':<15}")
    print("-" * 65)
    
    results = []
    
    for vocab_name in vocabs_to_run:
        vocab_dir = base_dir / vocab_name
        res = count_tokens(vocab_dir)
        
        if res:
            tokens, chars = res
            ratio = chars / tokens if tokens > 0 else 0
            print(f"{vocab_name:<30} | {tokens:<15} | {ratio:<15.2f}")
            results.append((vocab_name, tokens, ratio))
        else:
            print(f"{vocab_name:<30} | {'Error/NoRules':<15} | {'-':<15}")

if __name__ == "__main__":
    main()
