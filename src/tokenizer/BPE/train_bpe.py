
import argparse
import json
import os
from pathlib import Path
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors
from src.data.preprocess import clean_netlist_topology

def train_bpe(args):
    # 1. Prepare Iterator
    def entry_iterator():
        with open(args.index_file, 'r') as f:
            for line in f:
                entry = json.loads(line)
                if entry.get('split') != 'train':
                    continue
                
                # Resolve netlist path
                base_dir = Path(args.base_dir)
                net_rel = entry['netlist']
                if base_dir.name == 'ckt_dataset' and net_rel.startswith('ckt_dataset/'):
                     net_rel = net_rel.replace('ckt_dataset/', '', 1)
                netlist_path = base_dir / net_rel
                
                if not netlist_path.exists():
                     # try parent
                     if (base_dir.parent / entry['netlist']).exists():
                         netlist_path = base_dir.parent / entry['netlist']
                
                if netlist_path.exists():
                    raw_text = netlist_path.read_text()
                    cleaned_text = clean_netlist_topology(raw_text)
                    if cleaned_text:
                        yield cleaned_text

    # 2. Initialize Tokenizer (Byte-Level BPE for GPT-2 compatibility)
    tokenizer = Tokenizer(models.BPE())
    
    # Pre-tokenizer: ByteLevel (standard for GPT-2)
    # add_prefix_space=False for netlists usually, or True? 
    # Usually False unless we want to treat everything as sentence.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    # Decoder: ByteLevel
    tokenizer.decoder = decoders.ByteLevel()
    
    # 3. Train
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        special_tokens=["<PAD>", "<BOS>", "<EOS>", "<UNK>"],
        show_progress=True
    )
    
    print(f"Training tokenizer on {args.index_file}...")
    tokenizer.train_from_iterator(entry_iterator(), trainer=trainer)
    
    # 4. Post-Processing
    # We want BOS/EOS automatically added?
    # Usually dataset handles it, but let's just save the core tokenizer.
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "tokenizer.json"
    
    tokenizer.save(str(save_path))
    print(f"Tokenizer saved to {save_path}")
    print(f"Vocab Size: {tokenizer.get_vocab_size()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index_file", type=str, default="data/ckt_dataset/sim_valid_filtered_index.jsonl")
    parser.add_argument("--base_dir", type=str, default="data/ckt_dataset", help="Base directory for resolving relative paths")
    parser.add_argument("--vocab_size", type=int, default=32000)
    parser.add_argument("--min_frequency", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default="outputs/custom_bpe")
    args = parser.parse_args()
    
    train_bpe(args)
