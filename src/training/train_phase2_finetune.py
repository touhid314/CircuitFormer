"""
Phase 2: Fine-tuning Encoder-Decoder (BERT + Warm-Started Decoder)

Usage:
  # Standard Fine-tuning (after Phase 1)
  python3 -m src.training.train_phase2_finetune \
      --phase1_ckpt outputs/experiment2/phase1_decoder_best.pt \
      --epochs 200 \
      --batch_size 16 \
      --output_dir outputs/experiment2
 
  # Resume Fine-tuning
  python3 -m src.training.train_phase2_finetune \
      --resume_from_checkpoint outputs/checkpoint2_2/phase2_last.pt \
      --epochs 100 \
      --batch_size 8 \
      --output_dir outputs/checkpoint2_2

  python3 -m src.training.train_phase2_finetune \
    --phase1_ckpt "outputs/checkpoint2_2/phase1_decoder_best.pt" \
    --resume_from_checkpoint "outputs/checkpoint2_2/phase2_last.pt" \
    --data "data/ckt_dataset/sim_valid_filtered_index.jsonl" \
    --output_dir "outputs/checkpoint2_2" \
    --layers 24 \
    --dim 1020 \
    --batch_size 8 \
    --epochs 85 \
    --lr 2e-5 \
    --unfreeze_epoch 1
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
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import matplotlib.pyplot as plt

from src.tokenizer.CKT.CKT import CKT
from src.tokenizer.CKT.CKT import CKT
from src.tokenizer.BPE.BPEWrapper import BPEWrapper
from src.data.warm_start_data import CktDataset, collate_fn_phase2
from src.models.warm_start_model import get_phase2_model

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
    plt.savefig(output_dir / "phase2_loss.png")
    plt.close()

    # Plot PPL
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, val_ppl, label='Val PPL', marker='o', color='green')
    plt.title(f'Validation Perplexity {title_suffix}')
    plt.xlabel('Epoch')
    plt.ylabel('PPL')
    plt.legend()
    plt.grid(True)
    plt.savefig(output_dir / "phase2_ppl.png")
    plt.close()

def evaluate(model, loader, device):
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
        
    def encode(self, text):
        tokens = self.tokenizer.tokenize(text)
        ids = []
        for t in tokens:
            ids.append(self.tok2id.get(t, self.unk_id))
        return ids

def freeze_layers(model, epoch, unfreeze_epoch):
    """
    Stage 1 (epoch < unfreeze_epoch): Train only Cross-Attention and Projection.
    Stage 2 (epoch >= unfreeze_epoch): Train ALL layers.
    """
    if epoch < unfreeze_epoch:
        if epoch == 0:
            print(f"\n[Stage 1] Freezing Encoder/Decoder. Training ONLY Cross-Attention for {unfreeze_epoch} epochs.")
        
        # 1. Freeze EVERYTHING
        for param in model.parameters():
            param.requires_grad = False
            
        # 2. Unfreeze Cross-Attention and Projection
        trainable_params = 0
        for name, param in model.named_parameters():
             # 'enc_to_dec_proj' is the linear layer bridging dimensions
             # 'crossattention' is the specific block in GPT2Decoder
             # 'ln_cross_attn' is the LayerNorm associated with it
             if "enc_to_dec_proj" in name or "crossattention" in name or "ln_cross_attn" in name:
                 param.requires_grad = True
                 trainable_params += param.numel()
        
        if epoch == 0:
             print(f"[Stage 1] Active Parameters: {trainable_params:,}")

    elif epoch == unfreeze_epoch:
        print(f"\n[Stage 2] Unfreezing ALL layers for Full Fine-Tuning.")
        for param in model.parameters():
            param.requires_grad = True
            
        # Count total trainable parameters
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Stage 2] Active Parameters: {total_params:,}")
            
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save Full Configuration (including hardcoded defaults)
    config = vars(args)
    config.update({
        "n_head": 12,
        "n_positions": 1024,
        "max_len": 512,
        "activation_function": "gelu_new",
        "encoder_model": args.encoder_model
    })

    # Snapshot Vocab (Copy files for reproducibility)
    vocab_src_dir = Path(args.vocab_dir) # Use argument source
    vocab_dest_dir = output_dir / "vocab"
    vocab_dest_dir.mkdir(exist_ok=True)
    
    if (vocab_src_dir / "vocab_ids.json").exists():
        shutil.copy(vocab_src_dir / "vocab_ids.json", vocab_dest_dir)
    if (vocab_src_dir / "rules.txt").exists():
        shutil.copy(vocab_src_dir / "rules.txt", vocab_dest_dir)
    
    config["saved_vocab_path"] = str(vocab_dest_dir)

    with open(output_dir / "config_finetune.json", 'w') as f:
        json.dump(config, f, indent=4)
        print(f"Configuration saved to {output_dir / 'config_finetune.json'}")
    
    # 1. Setup Tokenizers
    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"Index file not found at {data_path}")
        
    base_path = data_path.parent
    
    vocab_path = Path(args.vocab_dir) / "vocab_ids.json"
    rules_path = Path(args.vocab_dir) / "rules.txt"
    
    # Encoder Tokenizer (Configurable)
    print(f"Loading Encoder Tokenizer: {args.encoder_model}")
    en_tokenizer = AutoTokenizer.from_pretrained(args.encoder_model)
    
    # Decoder Tokenizer
    if args.decoder_tokenizer == 'ckt':
        print("Loading Decoder Tokenizer: CKT")
        ckt = CKT()
        if rules_path.exists():
            ckt.load_rules(rules_path)
        
        tok2id = load_ckt_vocab(vocab_path)
        decoder_tokenizer = CKTWrapper(ckt, tok2id)
        vocab_size = len(tok2id)
        
    elif args.decoder_tokenizer != 'ckt':
        # BPE Mode (Tiktoken or Custom)
        # BPEWrapper handles detecting if it's a file path or a tiktoken name
        print(f"Loading Decoder Tokenizer: BPE ({args.decoder_tokenizer})")
        decoder_tokenizer = BPEWrapper(args.decoder_tokenizer)
        vocab_size = decoder_tokenizer.vocab_size
    else:
        raise ValueError(f"Unknown decoder tokenizer: {args.decoder_tokenizer}")
        
    print(f"Decoder Vocab Size: {vocab_size}")
    
    # Train: Aggressive shuffling (unless disabled)
    train_dataset = CktDataset(
        index_path=str(data_path),
        base_dir=str(base_path),
        split="train",
        tokenizer=decoder_tokenizer,
        max_len=512,
        mode="phase2",
        shuffle_lines=not args.no_shuffle
    )
    
    valid_dataset = CktDataset(
        index_path=str(data_path),
        base_dir=str(base_path),
        split="valid",
        tokenizer=decoder_tokenizer,
        max_len=512,
        mode="phase2",
        shuffle_lines=False
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size,
        collate_fn=lambda b: collate_fn_phase2(b, text_tokenizer=en_tokenizer, pad_id=decoder_tokenizer.pad_token_id, bos_id=decoder_tokenizer.bos_token_id),
        shuffle=True
    )
    
    valid_loader = DataLoader(
        valid_dataset, 
        batch_size=args.batch_size,
        collate_fn=lambda b: collate_fn_phase2(b, text_tokenizer=en_tokenizer, pad_id=decoder_tokenizer.pad_token_id, bos_id=decoder_tokenizer.bos_token_id),
        shuffle=False
    )
    
    # 3. Setup Model (Warm Start)
    if args.resume_from_checkpoint:
        print(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        # Initialize empty model structure
        model = get_phase2_model(
            vocab_size=vocab_size, 
            dim=args.dim, 
            layers=args.layers,
            bos_token_id=decoder_tokenizer.bos_token_id,
            eos_token_id=decoder_tokenizer.eos_token_id,
            pad_token_id=decoder_tokenizer.pad_token_id,
            encoder_model=args.encoder_model
        )
        
        checkpoint = torch.load(args.resume_from_checkpoint, map_location=device)
        
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            
            # Optimizer & Scheduler
            optimizer = AdamW(model.parameters(), lr=args.lr)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            total_steps = len(train_loader) * args.epochs
            warmup_steps = int(0.1 * total_steps)
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
            )
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            
            start_epoch = checkpoint['epoch'] + 1
            best_val_loss = checkpoint.get('best_val_loss', float('inf'))
            print(f"Resumed full state at Epoch {start_epoch}")
        else:
            model.load_state_dict(checkpoint)
            model.to(device)
            # Re-init optimizer/scheduler from scratch
            optimizer = AdamW(model.parameters(), lr=args.lr)
            total_steps = len(train_loader) * args.epochs
            warmup_steps = int(0.1 * total_steps)
            scheduler = get_linear_schedule_with_warmup(
                optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
            )
            start_epoch = 0
            best_val_loss = float('inf')
            print("Loaded model weights only (Legacy checkpoint). Resetting optimizer/epoch.")
        
    else:
        # Standard Start
        if args.decoder_tokenizer != 'ckt':
            print("WARNING: Using BPE Tokenizer. Phase 1 weights (CKT based) will be IGNORED due to vocab mismatch.")
            phase1_state_dict = None
        else:
            phase1_ckpt = args.phase1_ckpt
            if not os.path.exists(phase1_ckpt):
                raise FileNotFoundError(f"Phase 1 checkpoint not found at {phase1_ckpt}")
                
            print(f"Loading Phase 1 weights from {phase1_ckpt}")
            phase1_state_dict = torch.load(phase1_ckpt, map_location='cpu')
        
        model = get_phase2_model(
            phase1_state_dict=phase1_state_dict, 
            vocab_size=vocab_size, 
            dim=args.dim, 
            layers=args.layers,
            bos_token_id=decoder_tokenizer.bos_token_id,
            eos_token_id=decoder_tokenizer.eos_token_id,
            pad_token_id=decoder_tokenizer.pad_token_id,
            encoder_model=args.encoder_model
        )
        model.to(device)
        
        # Optimizer & Scheduler
        optimizer = AdamW(model.parameters(), lr=args.lr)
        
        total_steps = len(train_loader) * args.epochs
        warmup_steps = int(0.1 * total_steps)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        
        start_epoch = 0
        best_val_loss = float('inf')
    
    # Param Count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model Parameters (Phase 2): {total_params:,}")
    
    # 4. Logging
    log_path = output_dir / "training_log_phase2.csv"
    mode = 'a' if args.resume_from_checkpoint else 'w'
    with open(log_path, mode, newline='') as f:
        writer = csv.writer(f)
        if mode == 'w':
            writer.writerow(["Epoch", "Train_Loss", "Val_Loss", "Val_PPL"])
    
    print(f"Training for {args.epochs} epochs. Logs at {log_path}")
    
    # 5. Train Loop
    for epoch in range(start_epoch, args.epochs):
        # Handle Two-Stage Training (Freezing/Unfreezing)
        freeze_layers(model, epoch, args.unfreeze_epoch)
        
        model.train()
        total_train_loss = 0
        train_steps = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch in pbar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                labels=labels
            )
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
            
        # Live Plot
        try:
            plot_progress(log_path, output_dir, title_suffix="(Phase 2)")
        except Exception as e:
            print(f"Plotting failed: {e}")
            
        # Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            print(f"New Best Phase 2 Model! Val Loss: {best_val_loss:.4f}")
            torch.save(model.state_dict(), output_dir / "phase2_finetuned_best.pt")
            
        # Save Full State
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss
        }
        torch.save(checkpoint, output_dir / "phase2_last.pt")
    
    print(f"Training Complete. Best Phase 2 model at {output_dir / 'phase2_finetuned_best.pt'}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/ckt_dataset/index_filtered.jsonl")
    parser.add_argument("--phase1_ckpt", type=str, default="outputs/experiment1/phase1_decoder_best.pt") # defaulting to best
    parser.add_argument("--output_dir", type=str, default="outputs/experiment1")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5) # Lower LR for fine-tuning
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--unfreeze_epoch", type=int, default=5, help="Epoch to unfreeze all layers (Stage 2)")
    parser.add_argument("--vocab_dir", type=str, default="src/tokenizer/CKT/vocab", help="Path to vocabulary directory containing vocab_ids.json and rules.txt")
    parser.add_argument("--encoder_model", type=str, default="sentence-transformers/all-mpnet-base-v2", help="HuggingFace model ID for the encoder")
    parser.add_argument("--decoder_tokenizer", type=str, default="ckt", help="Tokenizer to use: 'ckt', 'o200k_base' (tiktoken), or path to tokenizer.json")
    parser.add_argument("--no_shuffle", action="store_true", help="Disable line shuffle augmentation in dataset")
    args = parser.parse_args()
    
    # Allow phase1_ckpt to be overridden or default to last if best doesn't exist
    if args.phase1_ckpt == "outputs/experiment1/phase1_decoder_best.pt" and not os.path.exists(args.phase1_ckpt):
        print("Best checkpoint not found, falling back to last checkpoint...")
        args.phase1_ckpt = "outputs/experiment1/phase1_decoder.pt"
        
    train(args)
