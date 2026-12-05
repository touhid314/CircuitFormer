"""
benchmarking baseline LLMs on testset at cktdataset.

Models to benchmark:
Navigator API:
- GPT OSS (120B) (gpt-oss-120b) navapi
- Llama (llama-3.3-70b-instruct) navapi
- mistral-large-2 (navapi)
- gemma (gemma-3-27b-it)

MPS API:
- GPT 3.5 turbo [done]
- GPT 4.1 [done]
- GPT 5.2 [done]
- gemini 2.5 pro [done]

Currently API unavailable:
- DeepSeek-V3.2 (685 billion)
- Qwen [no need]
- Kimi k2 [no need]

example use:
python -m src.benchmark.benchmark_baselines --model gemini-2.5-pro --grader_model gemini-3-flash-preview --workers 50

"""


import argparse
import json
import os
import re
from pathlib import Path
import sys
import concurrent.futures

# Ensure src can be imported
sys.path.append(os.getcwd())

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

from src.utils.llm_model import LLM_Model
from src.evaluation.eval_grader import run_grader

def clean_response(response: str) -> str:
    """Removes markdown code fences from the response if present."""
    response = str(response).strip()
    # Regex to capture content inside ```spice ... ``` or ``` ... ```
    match = re.search(r'```(?:\w+)?\s*(.*?)\s*```', response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return response

def process_sample(args_tuple):
    """
    Helper function to process a single sample.
    args_tuple: (index, item, llm_instance)
    """
    i, item, llm = args_tuple
    cid = str(i + 1)
    prompt = item.get('prompt', '')
    ground_truth = item.get('ground_truth', '')

    # Generate response
    try:
        response = llm.generate(prompt)
        prediction = clean_response(response)
    except Exception as e:
        prediction = f"ERROR_GENERATING_RESPONSE: {e}"

    # Format for grader
    lines = []
    lines.append("=" * 60)
    lines.append(f"Circuit ID: {cid}")
    lines.append(f"Prompt: {prompt}")
    lines.append("")
    lines.append("Predicted Netlist:")
    lines.append(prediction)
    lines.append("")
    lines.append("Ground Truth:")
    lines.append(ground_truth)
    lines.append("=" * 60)
    lines.append("")
    
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Benchmark Baseline LLMs on CKT Dataset")
    parser.add_argument("--test_file", type=str, default="data/circuitbench100/assertions/cktbench100_with_assertions.json", help="Path to the benchmark JSON file")
    parser.add_argument("--model", type=str, default="gpt-oss-120b", help="Model name to benchmark (must be compatible with LLM_Model wrapper, e.g. starts with gpt-)")
    parser.add_argument("--grader_model", type=str, default="gemini-2.0-flash-exp", help="Model to use for grading the output")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of test samples")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads (default: 8)")
    args = parser.parse_args()

    # Verify input file
    test_path = Path(args.test_file)
    if not test_path.exists():
        # Try absolute path from project root if relative path fails
        test_path = Path(os.getcwd()) / args.test_file
        if not test_path.exists():
            print(f"Error: Test file not found at {args.test_file}")
            return

    print(f"Loading test set from {test_path}...")
    with open(test_path, encoding='utf-8') as f:
        test_set = json.load(f)

    if args.limit:
        test_set = test_set[:args.limit]
        print(f"Limiting evaluation to first {args.limit} samples.")

    # Initialize Benchmark Model
    print(f"Initializing benchmark model: {args.model}")
    try:
        # Prompt engineering for netlist generation
        system_prompt = "You are an expert Analog Circuit Designer. Your task is to generate a valid SPICE netlist (according to ngspice syntax) based on the user's prompt. Output ONLY the SPICE netlist code. Do not include markdown formatting, explanations, or chatter. No need to include simulation commands, main focus of your generation is correct topology."
        llm = LLM_Model(model_name=args.model, system_content=system_prompt)
    except Exception as e:
        print(f"Failed to initialize model '{args.model}': {e}")
        print("Ensure checks in src/utils/llm_model.py (like API keys) are satisfied.")
        return

    output_lines = []
    print(f"Starting evaluation on {len(test_set)} samples with {args.workers} workers...")

    # Prepare arguments for parallel processing
    # We pass the same llm instance to all workers. 
    # The LLM_Model class and its underlying clients (OpenAI/Google) should be thread-safe for making HTTP requests.
    tasks = [(i, item, llm) for i, item in enumerate(test_set)]

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        # Use map to preserve order easily, or submit + as_completed. 
        # map returns an iterator that yields results in the order of the input.
        # We wrap the map iterator with tqdm for progress.
        results = list(tqdm(executor.map(process_sample, tasks), total=len(tasks)))
    
    output_lines.extend(results)

    # Save outputs
    out_dir = Path("results/benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Sanitize model name for filename
    safe_model_name = args.model.replace("/", "_").replace("-", "_")
    out_file = out_dir / f"{safe_model_name}_eval.txt"
    
    print(f"Saving evaluation inputs to {out_file}...")
    with open(out_file, 'w') as f:
        f.write("\n".join(output_lines))

    # Run Grader
    print(f"Running automated grading with {args.grader_model}...")
    try:
        run_grader(str(out_file), model_name=args.grader_model)
        print("Grading complete.")
    except Exception as e:
        print(f"Error during grading: {e}")

if __name__ == "__main__":
    main()