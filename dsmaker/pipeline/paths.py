"""Central path definitions for the dataset maker.

Layout (relative to the cktformer repo root):
    data/                    <- DATA_ROOT, the dataset workspace (gitignored)
        original_books&papers/   source PDFs
        temp/<book>/pdf2img/     rendered pages        (pdf2img.py)
        temp/<book>/img2fig/     detected figure crops (img2fig.py)
        cktimg/<book>/           crops classified as circuits (fig2ckt.py)
        ckt_dataset/             final dataset (images/ netlists/ metadata/ *.jsonl)
    models/doclayout_yolo_docstructbench_imgsz1024.pt
    tools/local_poppler/     poppler binaries for pdf2image

Paths stored inside the index files (e.g. "ckt_dataset/images/x.png",
"cktimg/<book>/page_0001_det001.png") are relative to DATA_ROOT, so run the
dsmaker scripts with DATA_ROOT as the working directory:
    cd data && python ../dsmaker/pipeline/ds_maker.py "original_books&papers/group1"
"""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
POPPLER_DIR = REPO_ROOT / "tools" / "local_poppler"
