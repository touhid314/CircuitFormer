from src.data.warm_start_data import CktDataset
from src.training.train_phase1_decoder import load_ckt_vocab, CKTWrapper
from src.tokenizer.CKT.CKT import CKT
from pathlib import Path
import tqdm

def main():
    base_path = Path("data/ckt_dataset")
    vocab_path = Path("src/tokenizer/CKT/vocab/vocab_ids.json")
    
    # Load Tokenizer
    tok2id = load_ckt_vocab(vocab_path)
    ckt = CKT() # Dummy, we just need wrapper logic
    ckt_wrapper = CKTWrapper(ckt, tok2id)
    
    print(f"Vocab Size: {len(tok2id)}")
    unk_id = tok2id.get("<UNK>", 3)
    
    splits = ["train", "valid", "test"]
    
    for split in splits:
        print(f"\n--- Checking Split: {split} ---")
        ds = CktDataset(
            index_path=str(base_path / "index_filtered.jsonl"),
            base_dir=str(base_path),
            split=split,
            tokenizer=ckt_wrapper,
            max_len=512,
            mode="phase1",
            shuffle_lines=False
        )
        
        if len(ds) == 0:
            print("Empty split.")
            continue
            
        print(f"Checking {len(ds)} samples...")
        
        total_tokens = 0
        total_unks = 0
        files_with_unk = 0
        
        # Check ALL samples (or limit)
        limit = 1000
        for i in range(min(len(ds), limit)):
            item = ds[i]
            ids = item['input_ids']
            
            unks = ids.count(unk_id)
            if unks > 0:
                files_with_unk += 1
                
            total_tokens += len(ids)
            total_unks += unks
            
        print(f"Total Tokens: {total_tokens}")
        print(f"Total UNKs: {total_unks}")
        if total_tokens > 0:
            print(f"UNK Rate: {total_unks/total_tokens:.4%}")
        print(f"Files with >0 UNK: {files_with_unk} / {min(len(ds), limit)}")

if __name__ == "__main__":
    main()
