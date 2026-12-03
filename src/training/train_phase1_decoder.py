"""
Phase 1: Decoder-Only Pre-training (Autoregressive on Shuffled Netlists)

Usage:
  # Standard Training
  python3 -m src.training.train_phase1_decoder \
      --epochs 100 \
      --batch_size 16 \
      --output_dir outputs/experiment2

  # Resume Training
  python3 -m src.training.train_phase1_decoder \
      --resume_from_checkpoint outputs/experiment2/phase1_decoder_best.pt \
      --epochs 100 \
      --batch_size 16 \
      --output_dir outputs/experiment2
"""
import os
import csv
import math
import argparse
import json
import torch
import random
import shutil
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from src.data.warm_start_data import CktDataset, collate_fn_phase1
from src.models.warm_start_model import get_phase1_model
from src.tokenizer.CKT.CKT import CKT
from src.tokenizer.CKT.CKT import CKT
from src.tokenizer.BPE.BPEWrapper import BPEWrapper
import matplotlib.pyplot as plt

def plot_progress(log_path, output_dir, title_suffix=""):
    epochs, train_loss, val_loss, val_ppl = [], [], [], []
    
    if not os.path.exists(log_path):
        return

    with open(log_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['Epoch']))
            train_loss.append(float(row['Train_Loss']))
            val_loss.append(float(row['Val_Loss']))
            val_ppl.append(float(row['Val_PPL']))

    if not epochs:
        return

    # Plot Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Train Loss', marker='o')
    plt.plot(epochs, val_loss, label='Val Loss', marker='o')
    plt.title(f'Training vs Validation Loss {title_suffix}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "phase1_loss.png")
    plt.close()

    # Plot PPL
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_ppl, label='Val PPL', marker='o', color='green')
    plt.title(f'Validation Perplexity {title_suffix}')
    plt.xlabel('Epoch')
    plt.ylabel('PPL')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "phase1_ppl.png")
    plt.close()

def evaluate(model, loader, device):
    # ... existing evaluate logic ...
    model.eval()
    total_loss = 0
    steps = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            steps += 1
            
    avg_loss = total_loss / steps if steps > 0 else 0
    perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')
    return avg_loss, perplexity





def load_ckt_vocab(path: Path):
    tok2id = json.loads(path.read_text())
    return tok2id

class CKTWrapper:
    def __init__(self, tokenizer, tok2id):
        self.tokenizer = tokenizer
        self.tok2id = tok2id
        self.unk_id = tok2id.get("<UNK>", 3)
        self.pad_token_id = tok2id.get("<PAD>", 0)
        self.bos_token_id = tok2id.get("<BOS>", 0)
        self.eos_token_id = tok2id.get("<EOS>", 2) # Assuming 2, verify in vocab
        # If EOS not in vocab, we need to handle it. Usually it is there.
        
    def tokenize_to_ids(self, text):
        tokens = self.tokenizer.tokenize(text)
        return [self.tok2id.get(t, self.unk_id) for t in tokens]

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    args.out_dir = str(output_dir) # Ensure string for serialization if needed
    
    # Save Full Configuration (including hardcoded defaults)
    config = vars(args)
    config.update({
        "n_head": 12,
        "n_positions": 1024,
        "max_len": 512,
        "activation_function": "gelu_new"
    })
    
    # Snapshot Vocab (Copy files for reproducibility)
    vocab_src_dir = Path(args.vocab_dir) 
    
    vocab_dest_dir = output_dir / "vocab"
    vocab_dest_dir.mkdir(exist_ok=True)
    
    if (vocab_src_dir / "vocab_ids.json").exists():
        shutil.copy(vocab_src_dir / "vocab_ids.json", vocab_dest_dir)
    if (vocab_src_dir / "rules.txt").exists():
        shutil.copy(vocab_src_dir / "rules.txt", vocab_dest_dir)
    
    config["saved_vocab_path"] = str(vocab_dest_dir)
    
    with open(output_dir / "config_pretrain.json", 'w') as f:
        json.dump(config, f, indent=4)
        print(f"Configuration saved to {output_dir / 'config_pretrain.json'}")

    # 1. Setup Tokenizer
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Index file not found at {data_path}")
    base_path = data_path.parent

    vocab_path = Path(args.vocab_dir) / "vocab_ids.json"
    rules_path = Path(args.vocab_dir) / "rules.txt"

    if args.decoder_tokenizer == 'ckt':
        print("Loading Tokenizer: CKT")
        ckt = CKT()
        if rules_path.exists():
            ckt.load_rules(rules_path)
        
        tok2id = load_ckt_vocab(vocab_path)
        tokenizer = CKTWrapper(ckt, tok2id)
        vocab_size = len(tok2id)
        
    elif args.decoder_tokenizer != 'ckt':
        print(f"Loading Tokenizer: BPE ({args.decoder_tokenizer})")
        tokenizer = BPEWrapper(args.decoder_tokenizer)
        vocab_size = tokenizer.vocab_size
    else:
        raise ValueError(f"Unknown tokenizer: {args.decoder_tokenizer}")

    print(f"Vocab Size: {vocab_size}")

    # 2. Setup Datasets
    # Train: Aggressive shuffling (unless disabled)
    train_dataset = CktDataset(
        index_path=str(data_path),
        base_dir=str(base_path),
        split="train",
        tokenizer=tokenizer,
        max_len=512,
        mode="phase1",
        shuffle_lines=not args.no_shuffle
    )
    
    # Valid: No shuffling (Stable baseline)
    valid_dataset = CktDataset(
        index_path=str(data_path),
        base_dir=str(base_path),
        split="valid",
        tokenizer=tokenizer,
        max_len=512,
        mode="phase1",
        shuffle_lines=False
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size,
        collate_fn=lambda b: collate_fn_phase1(b, pad_id=tokenizer.pad_token_id),
        shuffle=True
    )
    
    valid_loader = DataLoader(
        valid_dataset, 
        batch_size=args.batch_size,
        collate_fn=lambda b: collate_fn_phase1(b, pad_id=tokenizer.pad_token_id),
        shuffle=False
    )
    
    # 3. Setup Model
    model = get_phase1_model(
        vocab_size=vocab_size, 
        dim=args.dim, 
        layers=args.layers,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )
    model.to(device)
    
    # Param Count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model Parameters (Phase 1): {total_params:,}")
    
    # Optimizer & Scheduler
    optimizer = AdamW(model.parameters(), lr=args.lr)
    
    # Scheduler: Linear decay with warmup
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(0.1 * total_steps) # 10% warmup
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    
    # Checkpoint Resume Logic
    start_epoch = 0
    best_val_loss = float('inf')
    
    if args.resume_from_checkpoint:
        print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        checkpoint = torch.load(args.resume_from_checkpoint, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            # Full checkpoint (New System)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"Resumed full state at Epoch {start_epoch}")
        else:
            # Weights only (Old System / Best Model)
            model.load_state_dict(checkpoint)
            print("Loaded model weights only (Legacy checkpoint). Resetting optimizer/epoch.")
            start_epoch = 0
            # We treat this as a fresh start with pre-loaded weights
    
    # 4. Logging
    log_path = output_dir / "training_log.csv"
    mode = 'a' if args.resume_from_checkpoint else 'w'
    with open(log_path, mode, newline='') as f:
        writer = csv.writer(f)
        if mode == 'w':
            writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Val_PPL"])
    
    print(f"Training for {args.epochs} epochs. Logs at {log_path}")
    
    # 5. Train Loop
    for epoch in range(start_epoch, args.epochs):
        model.train()
        total_train_loss = 0
        train_steps = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            
            total_train_loss += loss.item()
            train_steps += 1
            pbar.set_postfix({'loss': f"{loss.item():.4f}", 'lr': f"{scheduler.get_last_lr()[0]:.2e}"})
            
        avg_train_loss = total_train_loss / train_steps
        
        # Validation
        print(f"Validating Epoch {epoch+1}...")
        val_loss, val_ppl = evaluate(model, valid_loader, device)
        
        print(f"Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}")
        
        # Log
        with open(log_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([epoch+1, avg_train_loss, val_loss, val_ppl])
            
        # Update Plots immediately
        plot_progress(log_path, output_dir)
            
        # Checkpoint
        # Save Best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"New Best Model! Val Loss: {best_val_loss:.4f}")
            torch.save(model.state_dict(), output_dir / "phase1_decoder_best.pt")
            
        # Save Last Full State
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss
        }
        torch.save(checkpoint, output_dir / "phase1_last.pt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4) # Slightly lower default
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--data", type=str, default="data/ckt_dataset/index_filtered.jsonl")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default="outputs/warm_start")
    parser.add_argument("--vocab_dir", type=str, default="src/tokenizer/CKT/vocab", help="Path to vocabulary directory containing vocab_ids.json and rules.txt")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--decoder_tokenizer", type=str, default="ckt", help="Tokenizer to use: 'ckt', 'o200k_base' (tiktoken), or path to tokenizer.json")
    parser.add_argument("--no_shuffle", action="store_true", help="Disable line shuffle augmentation in dataset")
    
    args = parser.parse_args()
    train(args)
