# dsmaker: dataset builder

Builds the CircuitFormer dataset (`data/ckt_dataset/`, published at
<https://huggingface.co/datasets/touhid314/cktformer-dataset>) from textbook
PDFs. Each circuit schematic in a book becomes a SPICE netlist, a short
description, possible names and a cropped image.

```
textbook PDF
  │ pipeline/pdf2img.py   render every page at 300 DPI                → data/temp/<book>/pdf2img/
  │ pipeline/img2fig.py   DocLayout-YOLO crops every "figure"         → data/temp/<book>/img2fig/
  │ pipeline/fig2ckt.py   local Gemma 3 4B: "is this a circuit?"      → data/cktimg/<book>/
  │ pipeline/ckt2nl.py    Gemini: crop + full page → netlist(s), names, description
  ▼
data/ckt_dataset/  images/  netlists/  metadata/  index.jsonl
```

`pipeline/ds_maker.py` runs all four stages for a PDF or a folder of PDFs.

## Layout

| Folder | Files | Purpose |
| --- | --- | --- |
| `pipeline/` | `ds_maker.py` (entry point), `pdf2img.py`, `img2fig.py`, `fig2ckt.py`, `ckt2nl.py`, `llm_model.py` (Gemini wrapper), `pdf2ckt.py` (stages 1–3 only, no LLM cost), `paths.py` (repo/data/model paths) | Building the dataset. These files import each other, so they stay together |
| `checks/` | `check_topology.py` (dangling nodes, disconnected graphs), `check_integrity.py` (every index entry has its image/netlist/metadata, no orphans), `inspect_ckt.py` (print one circuit by ID) | Validating the dataset |
| `index_tools/` | `make_filtered_index.py` (keep only allowed component types), `create_test_sample.py` (sample entries to draft a test set) | Making index files and test sets |
| `manual_audit/` | `build_further_manual_check.py`, `render_manual_check_pdf.py` | The 75-circuit manual audit in `data/further_manual_check/` |
| `requirements.txt` | | Python packages, grouped by folder |
| `.env.example` | | Template for `.env` (API keys, gitignored) |

## Setup

1. **Python packages:** `pip install -r dsmaker/requirements.txt`
2. **Poppler** (for `pdf2img.py`): `sudo apt install poppler-utils`, or pass
   a folder with the poppler binaries with `--poppler-path`.
3. **YOLO weights:** download `doclayout_yolo_docstructbench_imgsz1024.pt`
   from [juliozhao/DocLayout-YOLO-DocStructBench](https://huggingface.co/juliozhao/DocLayout-YOLO-DocStructBench)
   into `models/`:
   `hf download juliozhao/DocLayout-YOLO-DocStructBench doclayout_yolo_docstructbench_imgsz1024.pt --local-dir models`
4. **Ollama** running locally (`http://localhost:11434`) with the classifier
   model: `ollama pull gemma3:4b`. Free, no API key.
5. **Gemini API key** in `dsmaker/.env`: `cp dsmaker/.env.example dsmaker/.env`
   and fill in `GOOGLE_API_KEY`.

All scripts are run **from `data/`**, because paths stored in the index
(`ckt_dataset/...`, `cktimg/...`) are relative to it.

## Generating the dataset

### 1. Collect the PDFs
Put the books in `data/original_books&papers/<group>/`. The book name used
everywhere (folders, metadata `source.book`) is the PDF file name without
`.pdf`, so name the files cleanly (e.g. `Microelectronic Circuits (Adel S. Sedra, Kenneth C. Smith).pdf`).

### 2. Run the pipeline
```bash
cd data
python ../dsmaker/pipeline/ds_maker.py "original_books&papers/group1" \
    --outputs-root temp --split train
```
- Input can be one PDF or a folder of PDFs (processed one after another).
- `--pdf-threads`, `--fig-workers`, `--workers` limit parallelism (default:
  all CPUs). `--fig-model` / `--fig-host` change the Ollama classifier.
- **Resumable:** stages already done for a book are skipped (existing
  `temp/<book>/pdf2img/` or `cktimg/<book>/`), and crops already listed in
  `ckt_dataset/processed_sources.log` are not sent to Gemini again. Ctrl-C
  stops cleanly.
- **Cost:** one Gemini call per circuit crop (27,394 crops for the published
  dataset). The other stages are local. Stages 1–3 alone can be run with
  `pipeline/pdf2ckt.py` to check how many crops a book yields before paying.
- Each Gemini call returns a list (a crop can contain several circuits). Every
  circuit gets a random 8-digit ID `ckt_XXXXXXXX` and three files plus one
  line in `ckt_dataset/index.jsonl`:
  ```json
  {"id": "ckt_60518481", "split": "train",
   "image": "ckt_dataset/images/train/ckt_60518481.png",
   "netlist": "ckt_dataset/netlists/train/ckt_60518481.cir",
   "metadata": "ckt_dataset/metadata/train/ckt_60518481.json",
   "source_image": "cktimg/<book>/page_0028_det001.png"}
  ```
  `metadata` holds `desc`, `names` and `source: {book, page}`.
- The model is set by `MODEL_NAME` in `pipeline/ckt2nl.py` (currently
  `gemini-3-flash-preview`); the prompt is in `build_prompt()` there.

### 3. Post-process into the published form
The published dataset went through the steps below. **Steps a, d and the
Hugging Face upload were done with scripts that are not in this repo**, so
they are described here so they can be redone.

| Step | What | How |
| --- | --- | --- |
| a. Flatten | `images/train/x.png` → `images/x.png` (same for `netlists/`, `metadata/`) and drop `train/` from the index paths | Not in repo: move the files and rewrite the three paths in every index line |
| b. Simulation check | Run every netlist through ngspice; IDs that fail go to `errors_list.txt` (2,548 in the published set), which gives `sim_error_index.jsonl` and its complement `sim_valid_index.jsonl` (31,341) | From the repo root: `python3 -m src.simulation.simulation_check data/ckt_dataset/netlists --output-dir outputs/simulation_check` (adds placeholder `.model`/subcircuit lines, then runs ngspice on every netlist in parallel). The published list came from ngspice 43 on Windows. Tested 2026-12-03 on Linux with ngspice 42: all 2,548 published failures are reproduced, plus 319 extra ones, almost all `unknown parameter (l1)` on mutual-inductor lines, a difference between ngspice versions |
| c. Component filter | `sim_valid_filtered_index.jsonl` (18,011): sim-valid circuits without subcircuits (`X`). **This is the index all models were trained on** | `python ../dsmaker/index_tools/make_filtered_index.py --input-index ckt_dataset/sim_valid_index.jsonl --output-index ckt_dataset/sim_valid_filtered_index.jsonl --allowed ABCDEFGHIJKLMNOPQRSTUVWYZ`. Tested 2026-12-03: gives 18,007 of the 18,011; the 4 others have a title line starting with `X`, `μ` or `Ć`, which the script handles differently |
| d. Train/valid split | Set `"split"` to `train` (~94%) or `valid` (~6%) in the filtered index (published: 16,931 / 1,080) | Not in repo; the seed is unknown, so use the published index to get the same split |
| e. Clean book names | Remove download-site tags from `source.book`, `source_image` paths, folder names and PDF names | Name the PDFs cleanly in step 1 to skip this |
| f. Validate | | `python ../dsmaker/checks/check_integrity.py` and `python ../dsmaker/checks/check_topology.py` |

The older strict index `sim_valid_filtered_mini_index.jsonl` (17,253) does not
come out of `make_filtered_index.py` with its default allowed list (that gives
11,688), so it was made differently. No reported model used it.

### 4. Test set (CircuitBench)
`data/circuitbench100/` was built by sampling circuits
(`index_tools/create_test_sample.py`) and having an LLM paraphrase each
description into a design request. See `data/circuitbench100/README.md`.

### Reproducibility
Rerunning the pipeline gives a **comparable** dataset, not an identical one:
Gemini's output varies between runs, the IDs are random, and the Ollama
classifier can decide borderline figures differently. To work with the exact
published data, download it from Hugging Face.

## Other tools
```bash
cd data
python ../dsmaker/checks/inspect_ckt.py ckt_60518481                      # show one circuit
python ../dsmaker/manual_audit/build_further_manual_check.py --help       # rebuild the 75-sample audit (needs temp/ pages)
```
