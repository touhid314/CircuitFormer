"""
Evaluation & Inference Script for CKT-Transformer Phase 2
Supports both dataset-based evaluation and manual prompt inference.

Usage Examples:

1. Test Set Evaluation
   python3 -m src.evaluation.eval_warm_start \
     --model_path outputs/checkpoint6_noAugment/phase2_last.pt \
     --layers 24 --dim 1020 \
     --test_file data/circuitbench100/assertions/cktbench100_with_assertions.json \
     --vocab_path outputs/checkpoint6_noAugment/vocab

large encoder model:
python3 -m src.evaluation.eval_warm_start \
     --model_path outputs/checkpoint5_512/phase2_finetuned_best.pt \
     --layers 32 --dim 1200 \
     --test_file data/circuitbench100/assertions/cktbench100_with_assertions.json \
     --vocab_path outputs/checkpoint5_512/vocab
     --encoder_model "BAAI/bge-large-en-v1.5"

Design a boost converter circuit
design a circuit to convert low DC voltage to high DC voltage

2. Manual Prompt - Beam Search (Best for correctness)
   python3 -m src.evaluation.eval_warm_start \
     --model_path outputs/checkpoint4_512/phase2_last.pt \
     --layers 24 --dim 1020 \
     --vocab_path outputs/checkpoint4_512/vocab \
     --prompt "Design a BJT differential amplifier with an active load current mirror and a tail current source"

create a 3 stage ring oscillator using cmos inverters
connect a voltage source with a series RLC connection. additionally add a mosfet and bjt in the circuit.

3. Manual Prompt - Sampling (Best for creativity/variety)
   python3 -m src.evaluation.eval_warm_start \
     --model_path outputs/checkpoint2_2/phase2_finetuned_best.pt \
     --layers 24 --dim 1020 \
     --prompt "bjt biasing circuit" \
     --sample --temperature 0.8 --top_k 50
"""
import argparse
import torch
import json
import random
from pathlib import Path
from transformers import AutoTokenizer
from safetensors.torch import load_model
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.tokenizer.CKT.CKT import CKT
from src.tokenizer.CKT.CKT import CKT
from src.tokenizer.BPE.BPEWrapper import BPEWrapper
from src.models.warm_start_model import get_phase2_model
from src.models.warm_start_model import get_phase2_model
from src.training.train_phase1_decoder import load_ckt_vocab, CKTWrapper
from src.evaluation.eval_grader import run_grader
from src.utils.model_config import resolve_model_config


def print_model_size(model):
    param_size = 0
    buffer_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2
    num_params = sum(p.numel() for p in model.parameters())
    
    print("="*40)
    print(f"Model Summary:")
    print(f"Total Parameters: {num_params:,}")
    print(f"Model Size (Weights+Buffers): {size_all_mb:.2f} MB")
    print("="*40)


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Strategy: {'Sampling' if args.sample else f'Beam Search (Beams={args.beams})'}")
    
    # Generation config
    gen_kwargs = {
        "max_length": 512,
        "num_beams": args.beams,
        "length_penalty": 1.0,
        "early_stopping": True,
        "pad_token_id": 4
    }
    
    if args.sample:
        print(f"Strategy: Sampling (Temp={args.temperature}, TopK={args.top_k}, TopP={args.top_p})")
        gen_kwargs.update({
            "do_sample": True,
            "num_beams": 1,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p
        })

        # Default do_sample=False
        
    output_dir = Path(args.model_path).parent
    results_path = output_dir / "eval_results.txt"
    
    # 1. Setup Tokenizers
    print(f"Loading Encoder: {args.encoder_model}")
    en_tokenizer = AutoTokenizer.from_pretrained(args.encoder_model)
    
    if args.vocab_path:
        v_dir = Path(args.vocab_path)
    else:
        v_dir = Path("src/tokenizer/CKT/vocab")

    vocab_path = v_dir / "vocab_ids.json"
    rules_path = v_dir / "rules.txt"
    
    
    # Check tokenizer type
    is_bpe = args.decoder_tokenizer != 'ckt'
    
    if is_bpe:
        # Resolve 'bpe' shorthand to default
        tok_name = args.decoder_tokenizer
        if tok_name == 'bpe':
            tok_name = "o200k_base"
            
        print(f"Loading Decoder Tokenizer: BPE ({tok_name})")
        decoder_tokenizer = BPEWrapper(tok_name)
        vocab_size = decoder_tokenizer.vocab_size
        # Map tokens from the wrapper
        tok2id = {
            "<PAD>": decoder_tokenizer.pad_token_id,
            "<BOS>": decoder_tokenizer.bos_token_id,
            "<EOS>": decoder_tokenizer.eos_token_id,
        }
        if hasattr(decoder_tokenizer, 'unk_id'):
            tok2id["<UNK>"] = decoder_tokenizer.unk_id
        id2tok = {v: k for k, v in tok2id.items()}
    else:
        if not vocab_path.exists():
            raise FileNotFoundError(f"Vocab not found at {vocab_path}")

        ckt = CKT()
        if rules_path.exists():
            ckt.load_rules(rules_path)
        
        tok2id = load_ckt_vocab(vocab_path)
        id2tok = {v: k for k, v in tok2id.items()}
        decoder_tokenizer = CKTWrapper(ckt, tok2id)
        vocab_size = len(tok2id)
    
    # 2. Load Model
    model = get_phase2_model(
        vocab_size=vocab_size,
        dim=args.dim,
        layers=args.layers,
        bos_token_id=decoder_tokenizer.bos_token_id,
        eos_token_id=decoder_tokenizer.eos_token_id,
        pad_token_id=decoder_tokenizer.pad_token_id,
        encoder_model=args.encoder_model
    )
    if args.model_path.endswith(".safetensors"):
        # Weights-only export (e.g. downloaded from the Hugging Face Hub)
        load_model(model, args.model_path)
    else:
        checkpoint = torch.load(args.model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    print(f"Model loaded from {args.model_path}")
    print_model_size(model)


    # 3. Manual Prompt Evaluation
    if args.prompt:
        print(f"\nEvaluating Manual Prompt:")
        print(f"Input: {args.prompt}")
        
        # Encode
        enc_input = en_tokenizer(args.prompt, return_tensors="pt").to(device)
        
        # Generate
        gen_kwargs["decoder_start_token_id"] = tok2id.get("<BOS>", 0)
        gen_kwargs["eos_token_id"] = tok2id.get("<EOS>", 1)
        gen_kwargs["pad_token_id"] = tok2id.get("<PAD>", 4)
        
        outputs = model.generate(
            input_ids=enc_input['input_ids'],
            attention_mask=enc_input['attention_mask'],
            **gen_kwargs
        )
        
        # Decode
        pred_ids = outputs[0].cpu().tolist()
        
        if is_bpe:
             try:
                 pred_netlist = decoder_tokenizer.decode(pred_ids)
                 pred_netlist = pred_netlist.replace("<BOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()
             except Exception as e:
                 pred_netlist = f"Error decoding: {e}"
        else:
            pred_tokens = [id2tok.get(i, f"<UNK:{i}>") for i in pred_ids if i not in [tok2id.get("<BOS>"), tok2id.get("<PAD>")]]
            try:
                pred_netlist = ckt.decode(pred_tokens, ckt.rules).strip()
            except Exception as e:
                pred_netlist = f"Error decoding: {e}\nRaw Tokens: {pred_tokens}"
            
        print("\n--- Generated Netlist ---")
        print(pred_netlist)

    # 4. Test Set Evaluation
    if args.test_file:
        print(f"\nEvaluating Test Set: {args.test_file}")
        test_out_path = Path(args.output) if args.output else Path(args.model_path).parent / "test_set_eval.txt"
        if test_out_path.exists() and not args.overwrite:
            raise FileExistsError(f"{test_out_path} already exists. Pass --output <file> or --overwrite.")
        
        # Pre-set generation tokens
        gen_kwargs["decoder_start_token_id"] = tok2id.get("<BOS>", 0)
        gen_kwargs["eos_token_id"] = tok2id.get("<EOS>", 1)
        gen_kwargs["pad_token_id"] = tok2id.get("<PAD>", 4)

        with open(args.test_file, encoding='utf-8') as f:
            test_data = json.load(f)
            
        if args.limit:
            print(f"Limiting evaluation to first {args.limit} samples.")
            test_data = test_data[:args.limit]

        test_out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(test_out_path, 'w') as out_f:
            for idx, entry in enumerate(tqdm(test_data, desc="Evaluating Test Set"), 1):
                try:
                    p_text = entry.get('prompt', '')
                    gt_netlist = entry.get('ground_truth', '')
                    circuit_id = str(idx)  # Using serial number as requested
                    
                    if not p_text.strip():
                        continue
                    
                    # Encode
                    enc_input = en_tokenizer(p_text, return_tensors="pt", truncation=True, max_length=512).to(device)
                    
                    # Generate
                    outputs = model.generate(
                        input_ids=enc_input['input_ids'],
                        attention_mask=enc_input['attention_mask'],
                        **gen_kwargs
                    )
                    
                    # Decode
                    pred_ids = outputs[0].cpu().tolist()
                    
                    if is_bpe:
                        # BPE Decoding
                        # Remove BOS/EOS/PAD if present to clean up (optional)
                        # TiktokenWrapper.decode handles explicit IDs but we usually just want the text.
                        # We might want to strip special tokens manually if they appear?
                        # Using decode() directly.
                        try:
                             generated_netlist = decoder_tokenizer.decode(pred_ids)
                             # Cleanup special tokens strings if wrapper returned them
                             generated_netlist = generated_netlist.replace("<BOS>", "").replace("<EOS>", "").replace("<PAD>", "").strip()
                        except Exception as e:
                             generated_netlist = f"Error decoding: {e}"
                    else:
                        # CKT Decoding
                        pred_tokens = [id2tok.get(i, f"<UNK:{i}>") for i in pred_ids if i not in [tok2id.get("<BOS>"), tok2id.get("<PAD>")]]
                        try:
                            generated_netlist = ckt.decode(pred_tokens, ckt.rules).strip()
                        except Exception as e:
                            generated_netlist = f"Error decoding: {e}"

                    # Write to file in benchmark-compatible format
                    out_f.write("============================================================\n")
                    out_f.write(f"Circuit ID: {circuit_id}\n")
                    out_f.write(f"Prompt: {p_text}\n\n")
                    out_f.write("Predicted Netlist:\n")
                    out_f.write(f"{generated_netlist}\n\n")
                    out_f.write("Ground Truth:\n")
                    out_f.write(f"{gt_netlist}\n")
                    out_f.write("============================================================\n\n")
                    out_f.flush() 
                        
                except Exception as ex:
                    print(f"Error processing entry: {ex}")
                    out_f.write("============================================================\n")
                    out_f.write(f"Circuit ID: {idx}\n")
                    out_f.write("Error processing entry.\n")
                    out_f.write(f"Reason: {ex}\n")
                    out_f.write("============================================================\n\n")

    
        print(f"Test set evaluation saved to {test_out_path}")
    
        # Run grader if requested
        if args.grade:
            print("Running automatic grading on the output...")
            run_grader(str(test_out_path))
            return



if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="outputs/experiment1/phase2_finetuned.pt")
    parser.add_argument("--beams", type=int, default=4, help="Number of beams for beam search")

    parser.add_argument("--dim", type=int, default=None, help="Decoder embedding dimension")
    parser.add_argument("--layers", type=int, default=None, help="Number of decoder layers")
    parser.add_argument("--prompt", type=str, default=None, help="Manual prompt to evaluate (overrides dataset)")
    parser.add_argument("--sample", action="store_true", help="Use sampling instead of beam search")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for sampling")
    parser.add_argument("--top_k", type=int, default=50, help="Top-k sampling")
    parser.add_argument("--test_file", type=str, help="Path to test set json file")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test samples to evaluate")
    parser.add_argument("--top_p", type=float, default=0.9, help="Top-p sampling")
    parser.add_argument("--vocab_path", type=str, default=None, help="Path to vocab directory (containing vocab_ids.json and rules.txt)")
    parser.add_argument("--grade", action="store_true", help="Run grade analysis using LLM on the output")
    parser.add_argument("--encoder_model", type=str, default=None, help="HuggingFace model ID for the encoder")
    parser.add_argument("--decoder_tokenizer", type=str, default=None, help="Tokenizer type override: 'ckt', 'o200k_base', or path to tokenizer.json")
    parser.add_argument("--output", type=str, default=None, help="Where to write the test-set predictions (default: <model dir>/test_set_eval.txt)")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing output file")
    args = parser.parse_args()
    
    # Fill dim/layers/encoder/vocab/tokenizer from the run folder unless given
    cfg = resolve_model_config(args.model_path, dim=args.dim, layers=args.layers,
                               encoder_model=args.encoder_model, vocab_dir=args.vocab_path,
                               decoder_tokenizer=args.decoder_tokenizer)
    args.dim, args.layers = cfg["dim"], cfg["layers"]
    args.encoder_model, args.decoder_tokenizer = cfg["encoder_model"], cfg["decoder_tokenizer"]
    args.vocab_path = str(cfg["vocab_dir"]) if cfg["vocab_dir"] is not None else None

    evaluate(args)
