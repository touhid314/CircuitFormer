"""
Evaluation & Inference Script for CKT-Transformer Instruction Following
Evaluates performance on instruction following test set.

Usage Example:
    python3 -m src.evaluation.eval_instr_follow \
      --model_path outputs/checkpoint4_512/phase2_last.pt \
      --test_file data/archive/circuitbench/test_set_instruction_following.json \
      --dim 1020 --layers 24 \
      --vocab_path outputs/checkpoint4_512/vocab \
      --grade
"""

import argparse
import torch
import json
import time
import re
from pathlib import Path
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.tokenizer.CKT.CKT import CKT
from src.models.warm_start_model import get_phase2_model
from src.training.train_phase1_decoder import load_ckt_vocab, CKTWrapper
from src.utils.llm_model import LLM_Model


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


def grade_single_netlist(item: dict, model_name: str, pbar=None) -> dict:
    """
    Grades a single netlist item using the LLM.
    """
    max_retries = 2
    retry_delay = 3
    result = None

    for attempt in range(max_retries):
        try:
            # Initialize thread-local LLM instance
            llm = LLM_Model(
                model_name=model_name,
                system_content="You are an expert Analog Circuit Designer and SPICE Netlist Auditor.",
                return_json=True
            )
            
            prompt = f"""
            I WILL PROVIDE YOU WITH A PROMPT AND A PREDICTED NETLIST. EVALUATE WHETHER THE PREDICTED NETLIST CORRECTLY FOLLOWS THE INSTRUCTIONS IN THE PROMPT.
            FOCUS ON TOPOLOGY AND CONNECTIVITY. DO NOT JUDGE BASED ON COMPONENT VALUES OR SPECIFIC MODELS.
            
            **Data to Evaluate:**
            ----------------------------------
            Prompt: {item['prompt']}
            
            Predicted Netlist:
            {item['predicted_netlist']}
            ----------------------------------
            
            OUTPUT FORMAT:
            Return a JSON object with:
            {{
                "is_correct": boolean,
                "reason": "Very short explanation of your decision"
            }}
            """
            
            response = llm.generate(prompt)
            
            # Enforce JSON if it comes back as string
            if isinstance(response, str):
                try:
                    cleaned = re.search(r"\{.*\}", response, re.DOTALL)
                    if cleaned:
                        response = json.loads(cleaned.group(0))
                    else:
                        response = {"is_correct": False, "reason": "Failed to parse LLM response"}
                except Exception:
                    response = {"is_correct": False, "reason": "Failed to parse LLM response"}
            elif not isinstance(response, dict):
                response = {"is_correct": False, "reason": f"Unexpected response type: {type(response).__name__}"}

            result = {
                "id": item['id'],
                "is_correct": response.get("is_correct", False),
                "reason": response.get("reason", "No reason provided")
            }
            break

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
                continue
            result = {
                "id": item['id'],
                "is_correct": False,
                "reason": f"System Error: {e}"
            }
    
    if pbar:
        pbar.update(1)
        
    return result


def parse_generated_file(content: str):
    """
    Parses the raw content of the generated evaluation file.
    """
    raw_blocks = content.split("============================================================")
    parsed_items = []
    
    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
            
        try:
            cid_match = re.search(r"Circuit ID:\s*(.+)", block)
            prompt_match = re.search(r"Prompt:\s*(.+?)\n\nPredicted Netlist:", block, re.DOTALL)
            pred_match = re.search(r"Predicted Netlist:\s*(.+)", block, re.DOTALL)
            
            if cid_match and prompt_match and pred_match:
                item = {
                    "id": cid_match.group(1).strip(),
                    "prompt": prompt_match.group(1).strip(),
                    "predicted_netlist": pred_match.group(1).strip()
                }
                parsed_items.append(item)
        except Exception as e:
            print(f"Skipping malformed block: {e}")
            
    return parsed_items


def evaluate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Strategy: {'Sampling' if args.sample else f'Beam Search (Beams={args.beams})'}")
    
    output_dir = Path(args.model_path).parent
    out_eval_path = output_dir / "test_set_instruction_following_eval.txt"

    # 1. Setup Tokenizers
    en_tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/all-mpnet-base-v2')
    
    if args.vocab_path:
        v_dir = Path(args.vocab_path)
    else:
        v_dir = Path("src/tokenizer/CKT/vocab")

    vocab_path = v_dir / "vocab_ids.json"
    rules_path = v_dir / "rules.txt"
    
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocab not found at {vocab_path}")
    
    ckt = CKT()
    if rules_path.exists():
        ckt.load_rules(rules_path)
    
    tok2id = load_ckt_vocab(vocab_path)
    id2tok = {v: k for k, v in tok2id.items()}
    vocab_size = len(tok2id)
    
    # 2. Load Model
    model = get_phase2_model(
        vocab_size=vocab_size,
        dim=args.dim,
        layers=args.layers,
        bos_token_id=tok2id.get("<BOS>", 0),
        eos_token_id=tok2id.get("<EOS>", 1),
        pad_token_id=tok2id.get("<PAD>", 4)
    )
    checkpoint = torch.load(args.model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    print_model_size(model)

    # 3. Load Test Data
    with open(args.test_file, 'r') as f:
        test_data = json.load(f)
        
    if args.limit:
        test_data = test_data[:args.limit]

    # Generation Config
    gen_kwargs = {
        "max_length": 512,
        "num_beams": args.beams,
        "length_penalty": 1.0,
        "early_stopping": True,
        "pad_token_id": tok2id.get("<PAD>", 4),
        "decoder_start_token_id": tok2id.get("<BOS>", 0),
        "eos_token_id": tok2id.get("<EOS>", 1)
    }
    
    if args.sample:
        gen_kwargs.update({
            "do_sample": True,
            "num_beams": 1,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "top_p": args.top_p
        })

    # 4. Generate Predictions
    print(f"\nGenerating predictions for {len(test_data)} samples...")
    with open(out_eval_path, 'w') as out_f:
        for entry in tqdm(test_data, desc="Generating"):
            try:
                circuit_id = entry.get('id', 'N/A')
                p_text = entry.get('prompt', '')
                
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
                pred_tokens = [id2tok.get(i, f"<UNK:{i}>") for i in pred_ids if i not in [tok2id.get("<BOS>"), tok2id.get("<PAD>")]]
                try:
                    generated_netlist = ckt.decode(pred_tokens, ckt.rules).strip()
                except Exception as e:
                    generated_netlist = f"Error decoding: {e}"

                # Write Output
                out_f.write("============================================================\n")
                out_f.write(f"Circuit ID: {circuit_id}\n")
                out_f.write(f"Prompt: {p_text}\n\n")
                out_f.write("Predicted Netlist:\n")
                out_f.write(f"{generated_netlist}\n")
                out_f.write("============================================================\n\n")
                out_f.flush()

            except Exception as ex:
                print(f"Error processing ID {circuit_id}: {ex}")

    print(f"Generation complete. Saved to: {out_eval_path}")

    # 5. Grading
    if args.grade:
        print("\nStarting Automated Grading with Gemini...")
        
        # Read the file back to ensure consistency with grading expectations
        content = out_eval_path.read_text()
        items = parse_generated_file(content)
        
        results = []
        with ThreadPoolExecutor(max_workers=50) as executor:
            with tqdm(total=len(items)) as pbar:
                future_to_item = {
                    executor.submit(grade_single_netlist, item, args.grader_model, pbar): item 
                    for item in items
                }
                
                for future in as_completed(future_to_item):
                    results.append(future.result())

        # Sort and Report
        try:
            results.sort(key=lambda x: int(x['id']))
        except ValueError:
            results.sort(key=lambda x: x['id'])

        correct_count = sum(1 for r in results if r['is_correct'])
        total_count = len(results)
        percentage = (correct_count / total_count * 100) if total_count > 0 else 0

        report_lines = []
        report_lines.append(f"Total correct topology: {correct_count}/{total_count}")
        report_lines.append(f"Percentage of correct topology: {percentage:.1f}%")
        report_lines.append("-" * 40)
        
        for res in results:
            status = "[CORRECT]" if res['is_correct'] else "[INCORRECT]"
            line = f"Circuit ID: {res['id']} {status}"
            if not res['is_correct']:
                line += f" | Reason: {res['reason']}"
            report_lines.append(line)
            
        graded_out_path = out_eval_path.with_name(out_eval_path.stem + "_graded.txt")
        graded_out_path.write_text("\n".join(report_lines))
        
        print("\n" + "="*40)
        print("GRADING COMPLETED")
        print(f"Accuracy: {percentage:.1f}% ({correct_count}/{total_count})")
        print(f"Report saved to: {graded_out_path}")
        print("="*40 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--test_file", type=str, required=True, help="Path to instruction following test set json")
    
    # Model Config
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--vocab_path", type=str, default=None)
    
    # Generation Config
    parser.add_argument("--beams", type=int, default=4)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=0.9)
    
    # Grading Config
    parser.add_argument("--grade", action="store_true", help="Run LLM grading after generation")
    parser.add_argument("--grader_model", type=str, default="gemini-3-flash-preview")
    
    args = parser.parse_args()
    
    evaluate(args)