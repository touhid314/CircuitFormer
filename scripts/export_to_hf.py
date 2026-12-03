"""
Export a trained CircuitFormer run to a folder ready for the Hugging Face Hub.

    python3 scripts/export_to_hf.py \
        --checkpoint outputs/checkpoint4_512/phase2_last.pt \
        --out hf_upload/circuitformer

Writes model.safetensors (weights only, no optimizer state), a
config_finetune.json without machine-specific paths, and the CKT vocab/.
The model card (README.md) is written by hand.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_model

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.warm_start_model import get_phase2_model  # noqa: E402
from src.training.train_phase1_decoder import load_ckt_vocab  # noqa: E402
from src.utils.model_config import resolve_model_config  # noqa: E402

KEEP = ["dim", "layers", "n_head", "n_positions", "max_len", "activation_function",
        "encoder_model", "epochs", "batch_size", "lr", "unfreeze_epoch"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    ckpt_path = Path(args.checkpoint)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    cfg = resolve_model_config(ckpt_path)
    tok2id = load_ckt_vocab(cfg["vocab_dir"] / "vocab_ids.json")
    model = get_phase2_model(
        vocab_size=len(tok2id), dim=cfg["dim"], layers=cfg["layers"],
        bos_token_id=tok2id.get("<BOS>", 0), eos_token_id=tok2id.get("<EOS>", 1),
        pad_token_id=tok2id.get("<PAD>", 4), encoder_model=cfg["encoder_model"])
    state = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(state.get("model_state_dict", state))

    # save_model drops tied duplicates (e.g. lm_head = wte); load with load_model
    save_model(model, str(out / "model.safetensors"))

    config = json.loads((ckpt_path.parent / "config_finetune.json").read_text())
    clean = {k: config[k] for k in KEEP if k in config}
    clean["decoder_tokenizer"] = "ckt"
    clean["source_checkpoint"] = f"{ckpt_path.parent.name}/{ckpt_path.name}"
    (out / "config_finetune.json").write_text(json.dumps(clean, indent=2) + "\n")

    shutil.copytree(cfg["vocab_dir"], out / "vocab")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
