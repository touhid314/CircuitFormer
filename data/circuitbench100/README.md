# CircuitBench

Text-to-netlist benchmark for CircuitFormer. Every item is an LLM-paraphrased
circuit request plus the ground-truth SPICE netlist from `ckt_dataset`.
Predictions are scored by an LLM judge for topological correctness
(`src/evaluation/eval_grader.py`).

| File | Items | Fields | Notes |
|---|---|---|---|
| `CircuitBench100.json` | 100 | `id` (1–100), `prompt`, `ground_truth` | **Public release version** (2026-03-31). Same items, same order as `test_set.json`, with IDs anonymized |
| `test_set.json` | 100 | `id` (`ckt_…`), `prompt`, `ground_truth` | Internal version used by the eval scripts and baselines; the IDs link back to `ckt_dataset` |
| `aaai2027/TestSetNew.json` | 100 | `id` (1–100), `prompt`, `ground_truth` | Version used for the AAAI-27 paper and its assertion checker: same items as `test_set.json`, but circuit 41's prompt is reworded ("Using an NMOS transistor & one resistor as load…"). `aaai2027/` also has the ID map to `ckt_…` IDs, the category of each item, test-set statistics and topology-only ground truth |
| `test_set200.json` | 200 | `id` (`ckt_…`), `prompt`, `ground_truth` | Extended set: 99 of the 100 above + 101 more |

## Structural assertion checker

CircuitBench-100 includes a [structural assertion file](assertions/cktbench100_with_assertions.json)
and [checker](assertions/assertion_checker.py). See the [checker guide](aaai2027/README_assertion_checker.md)
for commands and scope.

## Usage
```bash
python3 -m src.evaluation.eval_warm_start --model_path <ckpt> --test_file data/circuitbench100/test_set.json ...
python3 -m src.benchmark.benchmark_baselines --model gpt-4.1     # default --test_file is test_set.json
```
Results are reported in the paper.
