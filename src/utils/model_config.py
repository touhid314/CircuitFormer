"""
Resolve the settings of a trained CircuitFormer checkpoint.

Every run folder (outputs/<run>/) holds the weights, a config_finetune.json
written by train_phase2_finetune.py, and a vocab/ folder with the CKT
vocabulary the model was trained with. The paths stored inside the config are
absolute paths from the training machine, so they are only used if they still
exist; otherwise the vocab/ folder next to the checkpoint is used.
"""
import json
from pathlib import Path

DEFAULTS = {
    "dim": 768,
    "layers": 4,
    "encoder_model": "sentence-transformers/all-mpnet-base-v2",
    "decoder_tokenizer": "ckt",
}


def resolve_model_config(model_path, dim=None, layers=None, encoder_model=None,
                         vocab_dir=None, decoder_tokenizer=None, verbose=True):
    """Fill every setting that was not given explicitly from the run folder.

    Returns a dict with keys dim, layers, encoder_model, vocab_dir (Path or None),
    decoder_tokenizer.
    """
    model_dir = Path(model_path).parent
    config = {}
    config_path = model_dir / "config_finetune.json"
    if config_path.exists():
        config = json.loads(config_path.read_text())
        if verbose:
            print(f"Loading configuration from {config_path}")

    def pick(name, given):
        if given is not None:
            return given
        value = config.get(name, DEFAULTS[name])
        if verbose and name in config:
            print(f"Auto-set {name}={value}")
        return value

    resolved = {
        "dim": pick("dim", dim),
        "layers": pick("layers", layers),
        "encoder_model": pick("encoder_model", encoder_model),
        "decoder_tokenizer": pick("decoder_tokenizer", decoder_tokenizer),
    }

    if vocab_dir is None:
        candidates = [config.get("saved_vocab_path"), model_dir / "vocab"]
        for cand in candidates:
            if cand and (Path(cand) / "vocab_ids.json").exists():
                vocab_dir = cand
                break
        if verbose and vocab_dir is not None:
            print(f"Auto-set vocab_dir={vocab_dir}")
    resolved["vocab_dir"] = Path(vocab_dir) if vocab_dir is not None else None
    return resolved
