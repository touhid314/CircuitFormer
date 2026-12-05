"""Run the CircuitFormer LLM judge on a saved prediction file."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.evaluation.eval_grader import main


if __name__ == "__main__":
    main()
