"""
Inference Script for CKT-Transformer

Usage:
  python3 -m src.inference \
    --model_path outputs/checkpoint4_512/phase2_last.pt \
    --instruction "common-source amplifier with resistive load"

  # or with the weights from the Hugging Face Hub:
  hf download touhid314/circuitformer --local-dir circuitformer
  python3 -m src.inference --model_path circuitformer/model.safetensors \
    --instruction "common-source amplifier with resistive load"

Model size, encoder and CKT vocabulary are read from the run folder
(config_finetune.json and vocab/ next to the checkpoint); override them with
--dim/--layers/--encoder_model/--vocab_dir.
"""
import argparse
import torch
import json
from pathlib import Path
from transformers import AutoTokenizer
from safetensors.torch import load_model

from src.tokenizer.CKT.CKT import CKT
from src.models.warm_start_model import get_phase2_model
from src.training.train_phase1_decoder import load_ckt_vocab, CKTWrapper
from src.utils.model_config import resolve_model_config
from src.tokenizer.BPE.BPEWrapper import BPEWrapper

def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    cfg = resolve_model_config(args.model_path, dim=args.dim, layers=args.layers,
                               encoder_model=args.encoder_model, vocab_dir=args.vocab_dir,
                               decoder_tokenizer=args.decoder_tokenizer)
    # 'ckt' (default) or, for the BPE baseline, 'bpe'/'o200k_base'/path to tokenizer.json
    is_bpe = cfg["decoder_tokenizer"] != "ckt"

    # 1. Setup Tokenizers
    en_tokenizer = AutoTokenizer.from_pretrained(cfg["encoder_model"])

    if is_bpe:
        tok_name = "o200k_base" if cfg["decoder_tokenizer"] == "bpe" else cfg["decoder_tokenizer"]
        bpe = BPEWrapper(tok_name)
        tok2id = {"<PAD>": bpe.pad_token_id, "<BOS>": bpe.bos_token_id, "<EOS>": bpe.eos_token_id}
        vocab_size = bpe.vocab_size
    else:
        if cfg["vocab_dir"] is None:
            raise FileNotFoundError("No CKT vocab found next to the checkpoint; pass --vocab_dir")
        vocab_path = cfg["vocab_dir"] / "vocab_ids.json"
        rules_path = cfg["vocab_dir"] / "rules.txt"

        ckt = CKT()
        if rules_path.exists():
            ckt.load_rules(rules_path)

        tok2id = load_ckt_vocab(vocab_path)
        id2tok = {v: k for k, v in tok2id.items()}
        vocab_size = len(tok2id)
    
    # 2. Load Model
    model = get_phase2_model(
        vocab_size=vocab_size,
        dim=cfg["dim"],
        layers=cfg["layers"],
        bos_token_id=tok2id.get("<BOS>", 0),
        eos_token_id=tok2id.get("<EOS>", 1),
        pad_token_id=tok2id.get("<PAD>", 4),
        encoder_model=cfg["encoder_model"]
    )
    if args.model_path:
        print(f"Loading checkpoint from {args.model_path}")
        if args.model_path.endswith(".safetensors"):
            # Weights-only export (e.g. downloaded from the Hugging Face Hub)
            load_model(model, args.model_path)
        else:
            checkpoint = torch.load(args.model_path, map_location=device)
            # Handle full checkpoint vs state_dict
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint
            model.load_state_dict(state_dict)
    else:
        print("Warning: No model path provided, using untrained weights.")
        
    model.to(device)
    model.eval()
    
    # 3. Generate
    text = args.instruction
    print("\n------------------------------------------------")
    print(f"Input: {text}")
    
    inputs = en_tokenizer(text, return_tensors="pt").to(device)
    
    gen_ids = model.generate(
        **inputs,
        max_length=512,
        num_beams=args.num_beams,
        do_sample=args.sample,
        temperature=args.temperature if args.sample else 1.0,
        top_k=args.top_k if args.sample else 50,
        top_p=args.top_p if args.sample else 1.0,
        early_stopping=True,
        # Take special tokens from the CKT vocab: the EncoderDecoderModel config
        # does not carry the decoder's EOS, so generation would never stop.
        decoder_start_token_id=tok2id.get("<BOS>", 0),
        eos_token_id=tok2id.get("<EOS>", 1),
        pad_token_id=tok2id.get("<PAD>", 4)
    )
    
    gen_ids_list = gen_ids[0].tolist()

    if is_bpe:
        netlist = bpe.decode(gen_ids_list)
        for special in ("<BOS>", "<EOS>", "<PAD>"):
            netlist = netlist.replace(special, "")
        print("\n--- Generated Netlist ---")
        print(netlist.strip())
        return

    # Detokenize (CKT)
    tokens = []
    for i in gen_ids_list:
        tok = id2tok.get(i, "")
        if tok == "<EOS>":
            break
        if tok in ["<PAD>", "<BOS>", ""]:
            continue
        tokens.append(tok)
        
    print("\n--- Generated Tokens ---")
    print(tokens)
    
    try:
        netlist = ckt.decode(tokens, ckt.rules)
        print("\n--- Generated Netlist ---")
        print(netlist)
    except Exception as e:
        print(f"\nError decoding: {e}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--instruction", type=str, required=True, help="Input description")
    parser.add_argument("--num_beams", type=int, default=4, help="Beam search size")
    parser.add_argument("--sample", action="store_true", help="Use sampling instead of greedy/beam")
    parser.add_argument("--temperature", type=float, default=1.0, help="Temperature for sampling")
    parser.add_argument("--top_k", type=int, default=50, help="Top K for sampling")
    parser.add_argument("--top_p", type=float, default=1.0, help="Top P (nucleus) for sampling")
    parser.add_argument("--dim", type=int, default=None, help="Decoder embedding dimension (default: from config_finetune.json)")
    parser.add_argument("--layers", type=int, default=None, help="Number of decoder layers (default: from config_finetune.json)")
    parser.add_argument("--encoder_model", type=str, default=None, help="Encoder HF model ID (default: from config_finetune.json)")
    parser.add_argument("--vocab_dir", type=str, default=None, help="CKT vocab directory (default: vocab/ next to the checkpoint)")
    parser.add_argument("--decoder_tokenizer", type=str, default=None, help="'ckt', 'bpe' or a tokenizer.json path (default: from config_finetune.json)")
    
    args = parser.parse_args()
    
    run_inference(args)
