
import json
import random
from pathlib import Path
from typing import List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from src.data.preprocess import clean_netlist_topology

class CktDataset(Dataset):
    def __init__(
        self, 
        index_path: str, 
        base_dir: str, 
        split: str, 
        tokenizer, 
        max_len: int = 512,
        mode: str = "phase1", # "phase1" (decoder-only) or "phase2" (seq2seq)
        shuffle_lines: bool = True
    ):
        self.samples = []
        self.base_dir = Path(base_dir)
        self.tokenizer = tokenizer # CKT tokenizer
        self.max_len = max_len
        self.mode = mode
        self.shuffle_lines = shuffle_lines

        # Load Index
        with open(index_path, 'r') as f:
            for line in f:
                entry = json.loads(line)
                if entry.get('split') == split:
                    self.samples.append(entry)
        
        # Load vocab size for pad/eos
        # Assuming tokenizer is generic CKT wrapper or standard
        # If it's the custom CKT tokenizer from src/tokenizer/CKT, we need to adapt
        self.pad_token_id = getattr(tokenizer, 'pad_token_id', 0)
        self.eos_token_id = getattr(tokenizer, 'eos_token_id', 1)
        
    def __len__(self):
        return len(self.samples)
    
    def process_netlist(self, netlist_text: str) -> str:
        # 1. Rigorous Topology Cleaning (Strips comments, values, models, title, commands)
        cleaned = clean_netlist_topology(netlist_text)
        
        if not self.shuffle_lines:
            return cleaned
            
        lines = [l.strip() for l in cleaned.split('\n') if l.strip()]
        if not lines:
            return ""
            
        # Strategy: Shuffle all lines as they are all components now.
        random.shuffle(lines)
        return '\n'.join(lines)

    def __getitem__(self, idx):
        entry = self.samples[idx]
        
        # Resolve Netlist Path
        net_rel = entry['netlist']
        if self.base_dir.name == 'ckt_dataset' and net_rel.startswith('ckt_dataset/'):
             net_rel = net_rel.replace('ckt_dataset/', '', 1)
        netlist_path = self.base_dir / net_rel
        
        if not netlist_path.exists():
             if (self.base_dir.parent / entry['netlist']).exists():
                 netlist_path = self.base_dir.parent / entry['netlist']

        try:
            netlist_text = netlist_path.read_text()
        except:
             # Fallback or error
             netlist_text = ".subckt error\n.ends"

        processed_netlist = self.process_netlist(netlist_text)
        
        # Tokenize Netlist
        # Note: The custom CKT tokenizer might be different from HF
        # output is list of ids
        # We'll assume self.tokenizer.encode() or .tokenize() returns ids
        if hasattr(self.tokenizer, 'encode'):
             # HuggingFace style or TiktokenWrapper (which has .encode -> list[int])
             netlist_ids = self.tokenizer.encode(processed_netlist)
        elif hasattr(self.tokenizer, 'tokenize_to_ids'):
             netlist_ids = self.tokenizer.tokenize_to_ids(processed_netlist)
        else:
             # Custom CKT Tokenizer fallback (CKT.py has tokenize -> list[str])
             tokens = self.tokenizer.tokenize(processed_netlist)
             # We need tok2id mapping if it's the raw CKT class
             # Assuming if we fallback here, self.tokenizer might be CKTWrapper-like but missing encode?
             # Actually existing code expected CKTWrapper which has encode. 
             # Only raw CKT is missing encode.
             # If we are here, it's likely raw CKT and we are in trouble unless we have access to map.
             # But CktDataset relies on tokenizer having .encode or wrapper logic.
             # Let's assume passed tokenizer is compliant.
             raise ValueError("Tokenizer must provide encode() or tokenize_to_ids()")
        
        # Resolve Special Tokens from tokenizer if possible, or use defaults
        bos_id = getattr(self.tokenizer, 'bos_token_id', 1) # Default 1 for BPE
        eos_id = getattr(self.tokenizer, 'eos_token_id', 2) # Default 2 for BPE

        # Ensure list and add BOS/EOS
        if isinstance(netlist_ids, torch.Tensor):
            netlist_ids = netlist_ids.tolist()

        # 1. Prepend BOS if not present
        if not netlist_ids:
             netlist_ids = [bos_id, eos_id]
        else:
             if netlist_ids[0] != bos_id:
                 netlist_ids = [bos_id] + netlist_ids
        
        # 2. Truncate (leaving room for EOS if we add it after)
        if len(netlist_ids) > self.max_len:
            netlist_ids = netlist_ids[:self.max_len]
            
        # 3. Append EOS if not present
        if netlist_ids[-1] != eos_id:
            if len(netlist_ids) < self.max_len:
                netlist_ids.append(eos_id)
            else:
                netlist_ids[-1] = eos_id

        if self.mode == "phase1":
            # Decoder Only: Input is netlist, Target is shifted netlist
            # Return src=netlist
            return {"input_ids": netlist_ids}
            
        elif self.mode == "phase2":
            # Seq2Seq: Input is English, Target is Netlist
            
            # Resolve Metadata Path
            meta_rel = entry['metadata']
            if self.base_dir.name == 'ckt_dataset' and meta_rel.startswith('ckt_dataset/'):
                 meta_rel = meta_rel.replace('ckt_dataset/', '', 1)
            
            meta_path = self.base_dir / meta_rel
            if not meta_path.exists():
                 # Fallback: maybe base_dir was supposed to be parent
                 # Try resolving from parent of base_dir if the original failed
                 if (self.base_dir.parent / entry['metadata']).exists():
                     meta_path = self.base_dir.parent / entry['metadata']
            
            meta = json.loads(meta_path.read_text())
            # "names" is a list, "desc" is a string
            names = meta.get("names", [])
            desc = meta.get("desc", "")
            
            # Combine all possible text sources
            all_texts = []
            if names:
                all_texts.extend(names)
            if desc:
                all_texts.append(desc)
                
            # Fallback if both empty
            if not all_texts:
                all_texts = [""]
                
            text = random.choice(all_texts)
            
            return {"text": text, "labels": netlist_ids}

def collate_fn_phase1(batch, pad_id=0):
    # Pad input_ids
    max_len = max(len(b['input_ids']) for b in batch)
    
    input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long) # Ignore masking
    
    for i, b in enumerate(batch):
        seq = b['input_ids']
        input_ids[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :len(seq)] = 1
        labels[i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }

def collate_fn_phase2(batch, text_tokenizer, pad_id=4, bos_id=0):
    # Batch encode text
    texts = [b['text'] for b in batch]
    enc_out = text_tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
    
    # Pad labels
    # We strip BOS from labels, so length is len(seq)-1
    max_label_len = max(len(b['labels']) - 1 for b in batch)
    labels = torch.full((len(batch), max_label_len), -100, dtype=torch.long) # -100 ignore index
    decoder_input_ids = torch.full((len(batch), max_label_len), pad_id, dtype=torch.long)
    
    for i, b in enumerate(batch):
        seq = b['labels'] # [BOS, T1, ..., EOS]
        
        # labels: [T1, ..., EOS] (remove BOS)
        # Note: If seq doesn't start with BOS, this logic fails. But CKT always adds BOS.
        lab_seq = seq[1:]
        labels[i, :len(lab_seq)] = torch.tensor(lab_seq, dtype=torch.long)
        
        # decoder_input_ids: [BOS, T1, ...] (remove EOS)
        in_seq = seq[:-1] 
        # Verify first token is BOS just to be safe, or force it?
        # seq from CKT has BOS at 0. So in_seq has BOS at 0.
        decoder_input_ids[i, :len(in_seq)] = torch.tensor(in_seq, dtype=torch.long)

    return {
        "input_ids": enc_out['input_ids'],
        "attention_mask": enc_out['attention_mask'],
        "decoder_input_ids": decoder_input_ids,
        "labels": labels
    }
