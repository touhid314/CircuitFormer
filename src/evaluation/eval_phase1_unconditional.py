import torch
import json
import argparse
from pathlib import Path
from src.models.warm_start_model import get_phase1_model
from src.tokenizer.CKT.CKT import CKT

def load_vocab(path):
    return json.loads(Path(path).read_text())

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load Vocab
    vocab_path = Path("src/tokenizer/CKT/vocab/vocab_ids.json")
    rules_path = Path("src/tokenizer/CKT/vocab/rules.txt")
    
    tok2id = load_vocab(vocab_path)
    id2tok = {v: k for k, v in tok2id.items()}
    vocab_size = len(tok2id)
    
    # Init CKT for decoding
    ckt = CKT()
    if rules_path.exists():
        ckt.load_rules(rules_path)

    # Load Model
    print(f"Loading Phase 1 model from {args.model_path}")
    # Note: Must match the training dimensions
    model = get_phase1_model(
        vocab_size=vocab_size,
        dim=args.dim,
        layers=args.layers,
        bos_token_id=tok2id.get("<BOS>", 0),
        eos_token_id=tok2id.get("<EOS>", 1),
        pad_token_id=tok2id.get("<PAD>", 4)
    )
    
    # Load Weights (Ignore missing keys if loading full checkpoint dict vs state_dict)
    checkpoint = torch.load(args.model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(device)
    model.eval()

    print(f"\nGenerating {args.num_samples} Unconditional Samples...")
    print("-" * 50)

    for i in range(args.num_samples):
        # Start with BOS
        input_ids = torch.tensor([[tok2id.get("<BOS>", 0)]], device=device)
        
        # Generate
        # We limit max_length to avoid infinite loops if EOS is missed
        output_ids = model.generate(
            input_ids, 
            max_length=512, 
            do_sample=True, # Random sampling to see variety
            top_k=50, 
            top_p=0.95,
            temperature=args.temperature,
            pad_token_id=tok2id.get("<PAD>", 4),
            eos_token_id=tok2id.get("<EOS>", 1)
        )
        
        # Decode
        generated_seq = output_ids[0].tolist()
        tokens = []
        for pid in generated_seq:
            tok = id2tok.get(pid, "")
            if tok in ["<BOS>", "<PAD>", ""]:
                continue
            if tok == "<EOS>":
                break
            tokens.append(tok)
            
        print(f"\nSample {i+1}:")
        print(f"Raw Tokens: {tokens}")
        try:
            # Decode using CKT rules
            netlist = ckt.decode(tokens, ckt.rules)
            print("Decoded Netlist:")
            print(netlist)
        except Exception as e:
            print(f"Decoding Failed: {e}")
            print("Raw Token List (Debug):", tokens)
            
    print("-" * 50)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()
    main(args)
