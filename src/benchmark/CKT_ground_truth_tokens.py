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

def main():
    json_path = Path("data/circuitbench100/assertions/cktbench100_with_assertions.json")
    rules_path = Path("outputs/checkpoint2_2/vocab/rules.txt")
    
    if not json_path.exists():
        print(f"Error: {json_path} not found.")
        return

    print(f"Loading test set from: {json_path}")
    print(f"Loading rules from: {rules_path}")

    # Init CKT
    ckt = CKT(rules_path=str(rules_path))
    
    try:
        data = json.loads(json_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as e:
        print(f"Error decoding JSON: {e}")
        return

    total_tokens = 0
    total_chars = 0
    circuit_count = 0
    
    print("-" * 75)
    print(f"{'ID':<15} | {'Tokens (CKT)':<15} | {'Chars':<15}")
    print("-" * 75)

    for entry in data:
        cid = entry.get("id", "unknown")
        ground_truth = entry.get("ground_truth", "")
        
        if not ground_truth:
            continue
            
        # Tokenize
        tokens = ckt.tokenize(ground_truth)
        count = len(tokens)
        chars = len(ground_truth)
        
        total_tokens += count
        total_chars += chars
        circuit_count += 1
        
        print(f"{cid:<15} | {count:<15} | {chars:<15}")

    print("-" * 75)
    print(f"Processed {circuit_count} circuits.")
    print(f"Total CKT Tokens: {total_tokens}")
    print(f"Total Characters: {total_chars}")
    
    if total_tokens > 0:
        ratio = total_chars / total_tokens
        print(f"Compression Ratio (Chars/Tokens): {ratio:.2f}")
    
    if circuit_count > 0:
        print(f"Average Tokens per Circuit: {total_tokens / circuit_count:.2f}")

if __name__ == "__main__":
    main()
