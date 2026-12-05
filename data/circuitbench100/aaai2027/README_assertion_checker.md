# CircuitBench-100 assertion checker

The [checker](../assertions/assertion_checker.py) loads the CircuitBench-100
[assertion file](../assertions/cktbench100_with_assertions.json) by default.

From the repository root, verify a generated netlist for case 5 or run the
reference self-test:

```bash
python data/circuitbench100/assertions/assertion_checker.py --id 5 --netlist my_generated.cir
python data/circuitbench100/assertions/assertion_checker.py --self-test
```

For a single netlist, exit code 0 means all case assertions passed and exit
code 1 means at least one failed. Omit `--netlist` to read from standard input.
Use `--testset` to select another assertion file.

The checker evaluates structural criteria such as device types, connectivity,
series and parallel relations, and required source waveforms. Topology matching
permits an unspecified transistor polarity where the device family matches.
Simulation and electrical performance are outside the scope of this checker.
