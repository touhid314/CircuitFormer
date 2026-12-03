"""
Usage:
python3 -m src.evaluation.eval_grader --eval_file  "outputs/checkpoint4_512/test_set_eval_last_copy.txt" --model gemini-3-flash-preview
"""

import argparse
import os
import json
import re
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from src.utils.llm_model import LLM_Model

def parse_eval_file(content: str):
    """
    Parses the raw content of the evaluation file into a list of test cases.
    """
    # Split by the separator used in benchmark script
    raw_blocks = content.split("============================================================")
    
    parsed_items = []
    
    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
            
        # Extract fields using regex or string splitting
        try:
            # We look for "Circuit ID:", "Prompt:", "Predicted Netlist:", "Ground Truth:"
            cid_match = re.search(r"Circuit ID:\s*(.+)", block)
            prompt_match = re.search(r"Prompt:\s*(.+?)\n\nPredicted Netlist:", block, re.DOTALL)
            pred_match = re.search(r"Predicted Netlist:\s*(.+?)\n\nGround Truth:", block, re.DOTALL)
            truth_match = re.search(r"Ground Truth:\s*(.+)", block, re.DOTALL)
            
            if cid_match and pred_match and truth_match:
                item = {
                    "id": cid_match.group(1).strip(),
                    "prompt": prompt_match.group(1).strip() if prompt_match else "N/A",
                    "predicted": pred_match.group(1).strip(),
                    "ground_truth": truth_match.group(1).strip()
                }
                parsed_items.append(item)
        except Exception as e:
            print(f"Skipping malformed block: {e}")
            
    return parsed_items

def grade_single_netlist(item: dict, model_name: str, pbar=None) -> dict:
    """
    Grades a single netlist item using the LLM.
    """
    max_retries = 2
    retry_delay = 3
    result = None

    for attempt in range(max_retries):
        try:
            # Initialize thread-local LLM instance (lightweight wrapper)
            llm = LLM_Model(
                model_name=model_name,
                system_content="You are an expert Analog Circuit Designer and SPICE Netlist Auditor.",
                return_json=True
            )
            
            prompt = f"""
            THERE ARE GENERATED VS GROUND TRUTH NETLIST FOR DIFFERENT PROMPTS. EVALUATE HOW MANY OF THESE NETLISTS ARE CORRECT. REMEMBER EVEN IF A NETLIST DOES NOT MATCH EXACTLY WITH THE GROUND TRUTH IT CAN BE CORRECT. USE YOUR OWN KNOWLEDGE ALSO TO DETERMINE WHETHER THE GENERATED TOPOLOGY IS CORRECT, THE GIVEN GROUND TRUTH IS FOR REFERENCE. REMEMBER IT'S A TOPOLOGY ONLY GENERATION TASK, SO ONLY CHECK WHETHER THE GENERATED TOPOLOGY IS CORRECT.
            DO NOT CARE ABOUT COMPONENT VALUES/GAINS OR MODELS, ONLY THE CONNECTION MATTERS, THE GENERATION WAS ONLY TRAINED TO PREDICT THE ELEMENT NAME AND CONNECTIONS, NO VALUES OR MODELS WERE TRAINED TO BE PREDICTED. SO EVALUATE TO CHECK ACCORDINGLY. 

            Be lenient while grading.

            **Data to Evaluate:**
            ----------------------------------
            Prompt: {item['prompt']}
            
            Ground Truth:
            {item['ground_truth']}
            
            Predicted Netlist:
            {item['predicted']}
            ----------------------------------
            
            OUTPUT FORMAT:
            Return a JSON object with:
            {{
                "is_correct": boolean,
                "reason": "Very short explanation if incorrect, otherwise 'Correct'"
            }}
            """
            
            response = llm.generate(prompt)
            
            # Enforce JSON if it comes back as string (wrapper handles most, but safety first)
            if isinstance(response, str):
                try:
                    cleaned = re.search(r"\{.*\}", response, re.DOTALL)
                    if cleaned:
                        response = json.loads(cleaned.group(0))
                    else:
                        response = {"is_correct": False, "error": True, "reason": "Failed to parse LLM response"}
                except Exception:
                    response = {"is_correct": False, "error": True, "reason": "Failed to parse LLM response"}
            elif not isinstance(response, dict):
                # Unexpected type from LLM (e.g. None when the API call failed)
                response = {"is_correct": False, "error": True, "reason": f"Unexpected response type: {type(response).__name__}"}

            result = {
                "id": item['id'],
                "is_correct": response.get("is_correct", False),
                "error": response.get("error", False),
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
                "error": True,
                "reason": f"System Error: {e}"
            }
    
    if pbar:
        pbar.update(1)
        
    return result

def run_grader(eval_file_path: str, model_name: str = "gemini-3-flash-preview", overwrite: bool = False):
    """Grade an eval file and write <stem>_graded.txt next to it.

    Returns the number of items that could not be graded (API/parse errors).
    Those are marked [ERROR] and left out of the score, so a missing API key
    cannot produce a fake 0/100.
    """
    eval_path = Path(eval_file_path)
    if not eval_path.exists():
        print(f"Error: File not found at {eval_path}")
        return
    out_path = eval_path.with_name(eval_path.stem + "_graded.txt")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} already exists. Pass --overwrite to replace it.")

    content = eval_path.read_text()
    if not content.strip():
        print("Error: Eval file is empty.")
        return

    print(f"Parsing evaluation file: {eval_path}")
    items = parse_eval_file(content)
    print(f"Found {len(items)} test cases. Starting parallel grading (model: {model_name})...")
    
    results = []
    
    # Run in parallel with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=50) as executor:
        # Create a progress bar
        with tqdm(total=len(items)) as pbar:
            # Submit all tasks
            future_to_item = {
                executor.submit(grade_single_netlist, item, model_name, pbar): item 
                for item in items
            }
            
            for future in as_completed(future_to_item):
                results.append(future.result())

    # Sort results by ID (assuming numeric IDs)
    try:
        results.sort(key=lambda x: int(x['id']))
    except ValueError:
        results.sort(key=lambda x: x['id'])

    # Generate Report
    error_count = sum(1 for r in results if r.get('error'))
    graded = [r for r in results if not r.get('error')]
    correct_count = sum(1 for r in graded if r['is_correct'])
    total_count = len(graded)
    percentage = (correct_count / total_count * 100) if total_count > 0 else 0
    
    report_lines = []
    if error_count:
        report_lines.append(f"INCOMPLETE: {error_count}/{len(results)} items could not be graded (see [ERROR] lines). Re-run before using this score.")
    report_lines.append(f"Total correct topology: {correct_count}/{total_count}")
    report_lines.append(f"Percentage of correct topology: {percentage:.1f}%")
    report_lines.append("-" * 40)
    
    for res in results:
        status = "[ERROR]" if res.get('error') else ("[CORRECT]" if res['is_correct'] else "[INCORRECT]")
        line = f"Circuit ID: {res['id']} {status}"
        if not res['is_correct']:
            line += f" | Reason: {res['reason']}"
        report_lines.append(line)
        
    output_text = "\n".join(report_lines)
    
    # Save to file
    out_path.write_text(output_text)
    
    print("\n" + "="*40)
    print("EVALUATION COMPLETED")
    print(f"Accuracy: {percentage:.1f}% ({correct_count}/{total_count})")
    print(f"Report saved to: {out_path}")
    if error_count:
        print(f"WARNING: {error_count} items could not be graded (API or parse errors); the score above leaves them out.")
    print("="*40 + "\n")
    return error_count


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated netlists using an LLM (Gemini) in parallel.")
    parser.add_argument("--eval_file", type=str, required=True, help="Path to the test_set_eval.txt file.")
    parser.add_argument("--model", type=str, default="gemini-3-flash-preview", help="Gemini model to use.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing <eval_file>_graded.txt")
    args = parser.parse_args()

    errors = run_grader(args.eval_file, args.model, overwrite=args.overwrite)
    if errors:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
