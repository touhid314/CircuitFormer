# CircuitBench-100

| File | Purpose |
| --- | --- |
| [CircuitBench100.json](CircuitBench100.json) | 100 circuit prompts and reference SPICE netlists |
| [cktbench100_with_assertions.json](cktbench100_with_assertions.json) | The same 100 cases with structural assertions |
| [assertion_checker.py](assertion_checker.py) | Deterministic topology evaluator |
| [llm_judge.py](llm_judge.py) | LLM grading for saved prediction files |

Run these commands from the repository root.

```bash
# Check one generated netlist for case 5.
python data/circuitbench100/assertion_checker.py --id 5 --netlist generated.cir

# Check the 100 reference netlists.
python data/circuitbench100/assertion_checker.py --self-test

# Grade the prediction file produced by the inference or baseline runner.
python data/circuitbench100/llm_judge.py --eval_file outputs/eval.txt
```

The LLM judge uses the project's configured model credentials. Use `--model`
to select the judge model. The assertion evaluator checks topology locally.
