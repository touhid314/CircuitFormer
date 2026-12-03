import torch
import argparse
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=str)
    args = parser.parse_args()
    
    print(f"Inspecting {args.path}...")
    try:
        data = torch.load(args.path, map_location='cpu')
    except Exception as e:
        print(f"Failed to load: {e}")
        return

    if isinstance(data, dict) and 'model_state_dict' in data:
        print("Detailed Checkpoint (contains 'model_state_dict')")
        state = data['model_state_dict']
    else:
        print("Weights Only Checkpoint")
        state = data
        
    print(f"Total Keys: {len(state)}")
    
    # Check for transformer layers
    layers = set()
    for k in state.keys():
        if "transformer.h." in k:
            # Extract layer num
            # transformer.h.0.xyz -> 0
            parts = k.split('.')
            try:
                idx = parts.index('h') + 1
                layers.add(int(parts[idx]))
            except:
                pass
                
    if layers:
        print(f"Detected Transformer Layers: {min(layers)} to {max(layers)} (Total {len(layers)})")
    else:
        print("No transformer.h keys found.")
        
    # Check dimensions
    if "transformer.wte.weight" in state:
        print(f"Embedding Shape: {state['transformer.wte.weight'].shape}")
    
    # Check layer 0 weight
    if "transformer.h.0.attn.c_attn.weight" in state:
         print(f"Layer 0 Attn Weight: {state['transformer.h.0.attn.c_attn.weight'].shape}")

if __name__ == "__main__":
    main()
