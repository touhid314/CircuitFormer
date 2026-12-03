import torch
import argparse
from pathlib import Path
from src.models.warm_start_model import get_phase2_model
from transformers import AutoTokenizer

def cosine_similarity(a, b):
    return torch.nn.functional.cosine_similarity(a, b, dim=0).item()

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Tokenizer
    model_name = "sentence-transformers/all-mpnet-base-v2"
    print(f"Loading Tokenizer ({model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 2. Load Model
    # Note: We load the FULL Phase 2 model to access the specific Encoder instance
    # If a checkpoint is provided, we load its weights (which might cover encoder if finetuned)
    # If no checkpoint, we just use the initialized BERT encoder (Pretrained).
    print("Initializing Phase 2 Model...")
    
    # We pass dummy args for decoder config, they don't affect encoder
    # But we need vocab_size for decoder init which is part of model init
    # We load CKT vocab purely to satisfy the function signature
    try:
        import json
        vocab_ids = json.loads(Path("src/tokenizer/CKT/vocab/vocab_ids.json").read_text())
        vocab_size = len(vocab_ids)
    except:
        vocab_size = 1000 # Dummy
        
    # from transformers import AutoModel
    # print(f"Initializing Model: {model_name}")
    # model = AutoModel.from_pretrained(model_name)
    # encoder = model 
    
    # Load via ACTUAL training definition
    print("Initializing Phase 2 Model via warm_start_model...")
    model = get_phase2_model(vocab_size=vocab_size)
    
    if args.model_path:
        print(f"Loading weights from {args.model_path}")
        checkpoint = torch.load(args.model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
            
        try:
            model.load_state_dict(state_dict, strict=False)
            print("Loaded weights (Strict=False).")
        except Exception as e:
            print(f"Warning: Load failed: {e}")

    model.to(device)
    model.eval()
    
    # Extract Encoder (EncoderDecoderModel API)
    encoder = model.get_encoder()
    
    # 3. Define Test Sentences
    sentences = [
        "Create a current source with resistors",
        "Generate a circuit with a current source and two resistors",
        "Make a voltage source connected to a capacitor",
        "Design a voltage source circuit",
        "The quick brown fox jumps over the lazy dog", # Control
        "A collection of random words without meaning" # Control
    ]
    
    if args.text:
        sentences = args.text
        
    print(f"\nEvaluating Embeddings for {len(sentences)} sentences...")
    print("-" * 60)
    
    embeddings = []
    
    with torch.no_grad():
        for text in sentences:
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)
            outputs = encoder(**inputs)
            # Use CLS token (index 0) or Mean Pooling
            # BERT typically uses CLS for classification/similarity
            cls_embedding = outputs.last_hidden_state[:, 0, :] # Shape [1, 768]
            embeddings.append(cls_embedding.squeeze(0))
            
    # 4. Compute Similarity Matrix
    print(f"{'Similarity':<20} | Text Pair")
    print("-" * 60)
    
    # Compare neighbors and specific pairs
    pairs = [
        (0, 1), # Current source vs Current source (Should be High)
        (2, 3), # Voltage source vs Voltage source (Should be High)
        (0, 2), # Current vs Voltage (Should be Medium/Low)
        (0, 4), # Current vs Fox (Should be very Low)
    ]
    
    # If custom text, compare all pairs implies too much output. 
    # Just compare first against all others if custom.
    if args.text:
        base = sentences[0]
        for i in range(1, len(sentences)):
            sim = cosine_similarity(embeddings[0], embeddings[i])
            print(f"{sim:.4f}             | '{base[:30]}...' vs '{sentences[i][:30]}...'")
    else:
        # Default scenario
        for i, j in pairs:
            sim = cosine_similarity(embeddings[i], embeddings[j])
            print(f"{sim:.4f}             | '{sentences[i][:30]}...' vs '{sentences[j][:30]}...'")

    print("-" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, help="Optional: Path to Phase 2 checkpoint")
    parser.add_argument("--text", nargs="+", help="Optional: Custom list of sentences to compare")
    args = parser.parse_args()
    main(args)
