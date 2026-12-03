"""
CKT - Circuit Tokenizer 
2025, Touhidul Islam
University of Florida
----

Train gRePair grammar and vocab over a corpus of netlists, after normalizing
each netlist with the shared topology normalizer.

Quick start:
    python3 src/tokenizer/CKT/CKT_train.py \
        --data data/ckt_dataset/sim_valid_filtered_index.jsonl \
        --vocab_size 16000 \
        --min_frequency 1 \
        --min_gain 1 \
        --max_arity 8 \
        --out_dir src/tokenizer/CKT/vocab_16000_freq1_gain1_arity8 \
        --include_ids
"""

from __future__ import annotations

import argparse
import json
import re
from collections import OrderedDict
from pathlib import Path
import sys
from typing import Iterable, List, Sequence, Set
from datetime import datetime

# Local imports with explicit paths
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer.CKT.CKT import CKT, NetlistGraph  # type: ignore  # noqa: E402
from src.tokenizer.CKT.normalizer import Normalizer  # type: ignore  # noqa: E402


def normalize_netlist(text: str) -> str:
    # Use the shared topology-only normalizer (handles F/H/K branches, ground ties).
    return Normalizer().normalize(text)


def aggregate_graph(paths: Sequence[Path], tokenizer: CKT) -> NetlistGraph:
    agg = NetlistGraph()
    for idx, path in enumerate(paths):
        norm = normalize_netlist(path.read_text())
        g = tokenizer._netlist_to_graph(norm)  # pylint: disable=protected-access
        prefix = f"f{idx}_"
        for edge in g.edges:
            nodes = tuple(f"{prefix}{n}" for n in edge.nodes)
            agg.add_edge(edge.label, nodes)
    return agg


def collect_corpus_tokens(paths: Sequence[Path], tokenizer: CKT) -> Set[str]:
    out: Set[str] = set()
    for path in paths:
        norm = normalize_netlist(path.read_text())
        g = tokenizer._netlist_to_graph(norm, preserve_names=False)  # pylint: disable=protected-access
        tokens: List[str] = ["<BOS>"]
        for e in g.edges:
            tokens.append(e.label)  # drop instance numbers; use type/prefix only
            tokens.extend(e.nodes)
            tokens.append("<SEP>")
        tokens.append("<EOS>")
        out.update(tokens)
    return out


def build_vocab(
    macros: Set[str],
    corpus_tokens: Set[str],
    vocab_size: int,
    extra_tokens: Iterable[str] = ("<BOS>", "<EOS>", "<SEP>", "<UNK>", "<PAD>"),
) -> List[str]:
    base_prefixes = set(CKT._NODE_COUNTS.keys())  # pylint: disable=protected-access
    vocab: List[str] = []
    seen: Set[str] = set()

    def add(tokens: Iterable[str]) -> None:
        nonlocal vocab
        for t in tokens:
            if t not in seen and len(vocab) < vocab_size:
                seen.add(t)
                vocab.append(t)

    # Order matters: always include specials, primitive labels, and node ids first.
    numeric_tokens = sorted({t for t in corpus_tokens if re.fullmatch(r"\d+", t)})
    add(extra_tokens)                      # <BOS>, <EOS>, <SEP>, <UNK>, <PAD>
    # Only add base prefixes that actually appear in the corpus
    present_prefixes = [p for p in sorted(base_prefixes) if p in corpus_tokens]
    add(present_prefixes)                  
    add(numeric_tokens)                    # node numbers seen in corpus
    add(sorted(macros))                    # learned subcircuits
    add(sorted(corpus_tokens - set(numeric_tokens)))  # remaining corpus tokens
    return vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "ckt_dataset" / "sim_valid_filtered_index.jsonl",
                    help="Index .jsonl or folder of .cir files (vocab_512 etc. were trained on the default index with --max_arity 4)")
    ap.add_argument("--limit", type=int, default=None, help="Number of netlists to use; default None = use all")
    ap.add_argument("--vocab_size", type=int, default=512)
    ap.add_argument("--min_frequency", type=int, default=2)
    ap.add_argument("--min_gain", type=int, default=1)
    ap.add_argument("--max_arity", type=int, default=8, help="Maximum allowed arity for learned rules")
    ap.add_argument(
        "--out_dir",
        type=Path,
        default=ROOT / "src" / "tokenizer" / "CKT" / "vocab",
        help="Directory to write vocab/rules (defaults to src/tokenizer/CKT/vocab)",
    )
    ap.add_argument("--include_ids", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    files = []
    if args.data.is_file() and args.data.suffix == ".jsonl":
        print(f"Loading index from: {args.data}")
        # Resolve base directory (parent of the jsonl file)
        base_dir = args.data.parent
        # Robust check: if index is inside a 'ckt_dataset' folder which is inside 'dsmaker', etc.
        # But usually parent is enough if paths in jsonl are relative to it OR valid from it.
        
        with open(args.data, 'r') as f:
            for line_idx, line in enumerate(f):
                if not line.strip(): continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    print(f"Skipping invalid JSON at line {line_idx}")
                    continue
                    
                # Strict filtering for training
                if entry.get('split') != "train":
                    continue
                    
                net_rel = entry.get('netlist', '')
                if not net_rel: continue
                
                # Path resolution logic mirrored from warm_start_data.py
                # If jsonl is in 'ckt_dataset', and paths start with 'ckt_dataset/', strip it?
                # Case 1: ckt_dataset/index.jsonl -> ckt_dataset/netlists/foo.cir
                # entry['netlist'] = "ckt_dataset/netlists/foo.cir"
                # path = base_dir / "ckt_dataset/netlists/foo.cir" -> WRONG (nested)
                
                # Check 1: Direct resolution
                p = base_dir / net_rel
                if p.exists():
                    files.append(p)
                    continue

                # Check 2: Strip 'ckt_dataset/' prefix if redundant
                # if base_dir ends with ckt_dataset and path starts with it
                if base_dir.name == 'ckt_dataset' and net_rel.startswith('ckt_dataset/'):
                    stripped = net_rel.replace('ckt_dataset/', '', 1)
                    p = base_dir / stripped
                    if p.exists():
                        files.append(p)
                        continue
                
                # Check 3: Maybe base_dir should be parent? (e.g. executed from dsmaker root)
                p = base_dir.parent / net_rel
                if p.exists():
                     files.append(p)
                     continue
                     
                # If we reach here, file arguably doesn't exist.
                # Do we warn? Maybe.
                # print(f"Warning: Could not resolve {net_rel}")

    elif args.data.is_dir():
        files = sorted(args.data.glob("*.cir"))
    
    if not files:
        print("No netlists found! Check your path or index file criteria.")
        sys.exit(1)
        
    if args.limit is not None:
        files = files[: args.limit]
    print(f"Found {len(files)} netlists to train on.")

    # First pass: collect corpus tokens to size the macro budget so vocab is not overrun by rules.
    probe_tokenizer = CKT(
        min_frequency=args.min_frequency,
        max_rules=args.vocab_size,
        min_gain=args.min_gain,
        max_arity=args.max_arity,
    )
    corpus_tokens = collect_corpus_tokens(files, probe_tokenizer)
    extras = ("<BOS>", "<EOS>", "<SEP>", "<UNK>", "<PAD>")
    numeric_tokens = {t for t in corpus_tokens if re.fullmatch(r"\d+", t)}
    base_prefixes = set(CKT._NODE_COUNTS.keys())  # pylint: disable=protected-access
    present_prefixes = [p for p in sorted(base_prefixes) if p in corpus_tokens]
    macro_budget = max(
        args.vocab_size - len(extras) - len(present_prefixes) - len(numeric_tokens),
        0,
    )

    compressor = CKT(
        min_frequency=args.min_frequency,
        max_rules=macro_budget,
        min_gain=args.min_gain,
        max_arity=args.max_arity,
    )

    agg = aggregate_graph(files, compressor)
    print("Aggregated corpus into a single graph; starting compression...")
    result = compressor.compress_graph(agg)
    print(f"Compression finished with {len(result.rule_order)} rules (budget {macro_budget}).")

    vocab = build_vocab(set(result.rules.keys()), corpus_tokens, args.vocab_size)
    (args.out_dir / "vocab.txt").write_text("\n".join(vocab))

    # Always save vocab_ids for ML workflows
    vocab_ids = OrderedDict((tok, idx) for idx, tok in enumerate(vocab))
    (args.out_dir / "vocab_ids.json").write_text(json.dumps(vocab_ids, indent=2))

    rules_out: List[str] = []
    for name in result.rule_order:
        r = result.rules[name]
        rules_out.append(
            f"{r.name}: {r.left_label}+{r.right_label} "
            f"arity={r.arity} shared={r.shared_count} span={r.span} "
            f"placeholders={r.external_placeholders} "
            f"left={r.left_pattern} right={r.right_pattern}"
        )
    (args.out_dir / "rules.txt").write_text("\n".join(rules_out))

    # Save training metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "training_parameters": {
            "vocab_size": args.vocab_size,
            "min_frequency": args.min_frequency,
            "min_gain": args.min_gain,
            "max_arity": args.max_arity,
            "data_path": str(args.data),
            "num_files": len(files),
            "limit": args.limit,
        },
        "output": {
            "vocab_size_actual": len(vocab),
            "num_rules": len(result.rule_order),
            "macro_budget": macro_budget,
        },
    }
    (args.out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))

    print(f"Wrote vocab ({len(vocab)}) to {args.out_dir/'vocab.txt'}")
    print(f"Wrote vocab_ids.json to {args.out_dir/'vocab_ids.json'}")
    print(f"Wrote {len(result.rule_order)} rules to {args.out_dir/'rules.txt'}")
    print(f"Wrote training metadata to {args.out_dir/'metadata.json'}")


if __name__ == "__main__":
    main()
