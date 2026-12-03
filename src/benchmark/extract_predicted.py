
import re
from pathlib import Path

def main():
    file_path = Path("results/benchmark/gpt_oss_120b_eval2.txt")
    if not file_path.exists():
        print("File not found.")
        return

    content = file_path.read_text(encoding="utf-8")
    
    # Regex to capture content between "Predicted Netlist:" and "Ground Truth:"
    # Using dotall to match newlines
    pattern = re.compile(r"Predicted Netlist:\s*(.*?)\s*Ground Truth:", re.DOTALL)
    
    matches = pattern.findall(content)
    
    output_path = Path("results/benchmark/predicted_netlists.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for match in matches:
            f.write(match.strip())
            f.write("\n\n") # Separator between netlists
    
    print(f"Extracted {len(matches)} netlists to {output_path}")

if __name__ == "__main__":
    main()
