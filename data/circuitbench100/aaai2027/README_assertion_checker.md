# Assertion Checker for CircuitBench

Deterministic, code-based verification of generated SPICE netlists against
per-prompt structural assertions. No LLM, no node-name or component-value
dependence — assertions check topology only (device counts, motifs,
series/parallel relations, grounding, source waveforms).

## Files

- `TestSetNew_with_assertions.json` — the 100 test cases (`id`, `prompt`,
  `ground_truth`) plus an `assertions` list per case.
- `assertion_checker.py` — parser, motif detectors, assertion evaluator, CLI.
- `TestSetNew.json` — original benchmark (unchanged).

## Usage

Verify a generated netlist against the assertions of test case 5:

```
python assertion_checker.py --id 5 --netlist my_generated.cir
```

Or pipe the netlist via stdin:

```
type my_generated.cir | python assertion_checker.py --id 5
```

Output: one PASS/FAIL line per assertion (with the reason), then a final
`VERDICT: PASS|FAIL`. Exit code is 0 on pass, 1 on fail — use it in scripts:

```
python assertion_checker.py --id 5 --netlist gen.cir -q   # verdict only
```

Self-test (every ground truth must pass its own assertions — run after any
edit to the assertions or the checker):

```
python assertion_checker.py --self-test
```

Currently passes 100/100.

## Assertion schema

Each test case carries a list of JSON assertions. All must hold for a PASS.

| check | example | meaning |
|---|---|---|
| `count` | `{"check":"count","device":"NMOS","min":2,"max":2}` | device-class count in range |
| `motif` | `{"check":"motif","name":"diff_pair_mos","min":1}` | graph motif occurrences |
| `series` | `{"check":"series","a":"R","b":"D"}` | an R and a D share a degree-2 internal net |
| `parallel` | `{"check":"parallel","a":"R","b":"C"}` | two devices share both nets |
| `grounded` | `{"check":"grounded","device":"C","min":2}` | devices with a terminal on node 0 |
| `ungrounded` | `{"check":"ungrounded","device":"L","min":2}` | devices with no terminal on node 0 |
| `all_nets_degree` | `{"check":"all_nets_degree","value":2}` | every net has exactly N terminals (single loop) |
| `source_kind` | `{"check":"source_kind","kind":"PULSE"}` | a V/I line contains this waveform keyword |
| `any` | `{"check":"any","of":[...]}` | at least one sub-assertion holds |

Device classes: SPICE letters (`R C L D Q M J Z S V I E F G H K T`) plus
semantic classes `NMOS`, `PMOS`, `NPN`, `PNP`.

Motifs (terminal-level graph matching): `diode_connected_mos`,
`diode_connected_bjt`, `cmos_inverter`, `cmos_tgate`, `current_mirror_mos`,
`current_mirror_bjt`, `diff_pair_mos`, `diff_pair_bjt`, `cascode_mos`,
`cascode_bjt`, `push_pull_mos`, `push_pull_bjt`, `darlington`,
`cross_coupled_mos`, `parallel_mos`, `parallel_bjt`.

## Authoring principle

Assertions encode only constraints stated or implied by the prompt —
component presence, prompt-specified counts (e.g. "two-stage", "5th-order"),
required motifs, and connectivity. They are necessary conditions any correct
topology must satisfy, never similarity to the single ground-truth netlist,
so alternative correct topologies pass. Exact counts (`min`==`max`) are used
only where the prompt pins the number down; otherwise lower bounds.

Precedent: deterministic requirement checking follows AnalogXpert (ISEDA
2025, "proofreading checker") and AnalogCoder's requirement-check stage
(AAAI 2025).

## Notes

- BJT polarity is inferred from the model token (NPN/PNP keywords or known
  parts, e.g. 2N2222 -> NPN, 2N2907/BC557 -> PNP); MOS polarity from the
  model name (NMOS/PMOS, nch/pch). Unknown BJT models default to NPN.
- The parser skips comments (`*`), dot-lines (`.model`, `.end`, ...) and
  SPICE title lines, and validates each line per device type, so title lines
  starting with a device letter (e.g. "Series RLC Circuit") are not
  misparsed as devices.
- MOS bulk terminals and switch/controlled-source sensing terminals are
  excluded from the connectivity graph.
