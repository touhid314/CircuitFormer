# CircuitBench

Text-to-netlist benchmark for CircuitFormer. Every item is an LLM-paraphrased
circuit request plus the ground-truth SPICE netlist from `ckt_dataset`.
Predictions are scored by an LLM judge for topological correctness
(`src/evaluation/eval_grader.py`).

The [CircuitBench-100 file](assertions/cktbench100_with_assertions.json) contains
all 100 cases with IDs, prompts, reference netlists, and structural assertions.

## Structural assertion checker

The [checker](assertions/assertion_checker.py) loads this file by default.
See the [checker guide](aaai2027/README_assertion_checker.md) for commands and scope.

## Usage
```bash
python3 -m src.evaluation.eval_warm_start --model_path <ckpt> --test_file data/circuitbench100/assertions/cktbench100_with_assertions.json ...
python3 -m src.benchmark.benchmark_baselines --model gpt-4.1
```
Results are reported in the paper.
