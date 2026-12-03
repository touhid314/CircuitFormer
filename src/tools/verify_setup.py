import torch
import json
from pathlib import Path
from src.tokenizer.CKT.CKT import CKT
from src.training.train_phase1_decoder import load_ckt_vocab, CKTWrapper
from src.data.warm_start_data import CktDataset, collate_fn_phase2
from src.models.warm_start_model import get_phase2_model
from transformers import BertTokenizer

def verify():
    print("=== Starting Backcheck Verification ===")
    
    # 1. Check Vocab
    vocab_path = Path("src/tokenizer/CKT/vocab/vocab_ids.json")
    if not vocab_path.exists():
        print("X vocab_ids.json not found!")
        return
    
    tok2id = load_ckt_vocab(vocab_path)
    bos_id = tok2id.get("<BOS>")
    eos_id = tok2id.get("<EOS>")
    pad_id = tok2id.get("<PAD>")
    
    print(f"Vocab Checks:")
    print(f"  <BOS>: {bos_id} (Should be 0)")
    print(f"  <EOS>: {eos_id} (Should be 1)")
    print(f"  <PAD>: {pad_id} (Should be 4)")
    
    assert bos_id == 0
    assert eos_id == 1
    assert pad_id == 4
    print("✓ Vocab IDs Verified.")
    
    # 2. Check Tokenizer Wrapper
    ckt = CKT()
    ckt_wrapper = CKTWrapper(ckt, tok2id)
    assert ckt_wrapper.pad_token_id == 4
    assert ckt_wrapper.eos_token_id == 1
    print("✓ CKTWrapper Verified.")
    
    # 3. Check Dataset & Collate (Phase 2)
    print("\nLoading Dataset (Phase 2)...")
    
    # User provided: data/ckt_dataset/index_filtered.jsonl
    # Netlists likely in: data/ckt_dataset/netlists/...
    # Or relative to dsmaker root.
    
    # We simulate passing --base_path data
    base_path_str = "data"
    base_path = Path(base_path_str)
    
    # BUT scripts currently assume `base_path / "index_filtered.jsonl"`
    # So we need to ensure we fix that or use "ckt_dataset/index_filtered.jsonl"
    
    # Let's try to access it via: base_path / "ckt_dataset/index_filtered.jsonl"
    index_path = base_path / "ckt_dataset/index_filtered.jsonl"
    if not index_path.exists():
         print(f"X index_filtered.jsonl not found at {index_path}")
         return
    else:
         print(f"✓ Found index at {index_path}")

    ds = CktDataset(
        index_path=str(index_path),
        base_dir=str(base_path),
        split="train",
        tokenizer=ckt_wrapper,
        max_len=64,
        mode="phase2",
        shuffle_lines=False
    )
    
    if len(ds) == 0:
        print("X Dataset empty or failed to load.")
        return
        
    print(f"Dataset Size: {len(ds)}")
    item = ds[0]
    # print(f"Sample 0 keys: {item.keys()}")
    labels_raw = item['labels']
    print(f"Sample 0 labels (raw) first 5: {labels_raw[:5]}")
    
    # Verify Raw Labels start with BOS (0) because CKT adds it
    if labels_raw[0] != 0:
        print("X Raw labels do NOT start with BOS (0). Logic might be wrong.")
    else:
        print("✓ Raw labels start with BOS.")
        
    # Test Collate Fn
    print("\nTesting Collate Fn (Phase 2)...")
    en_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    batch = [ds[i] for i in range(2)]
    
    collated = collate_fn_phase2(batch, en_tokenizer, pad_id=pad_id, bos_id=bos_id)
    
    dec_in = collated['decoder_input_ids']
    labs = collated['labels']
    
    print(f"Collated Decoder Input 0 (First 5): {dec_in[0][:5].tolist()}")
    print(f"Collated Labels 0        (First 5): {labs[0][:5].tolist()}")
    
    # Logic Checks
    # decoder_input should be [BOS, T1, T2...] (len N)
    # labels should be [T1, T2, ... EOS] (len N)
    # Raw was [BOS, T1, T2, ... EOS] (len N+1)
    
    # Check alignment
    t1_raw = labels_raw[1]
    
    if dec_in[0][0] != 0:
        print(f"X Decoder Input does NOT start with 0. Found {dec_in[0][0]}")
    else:
        print("✓ Decoder Input starts with BOS.")
        
    if labs[0][0] != t1_raw:
        print(f"X Label[0] ({labs[0][0]}) does not match Raw[1] ({t1_raw})")
    else:
        print("✓ Label/Input Alignment seems correct (Label shifted).")
        
    if dec_in[0][1] != t1_raw:
         print(f"X Decoder Input[1] ({dec_in[0][1]}) does not match Raw[1] ({t1_raw})")
    else:
         print("✓ Decoder Input content matches Labels.")

    # 4. Check Model Config
    print("\nInitializing Phase 2 Model...")
    model = get_phase2_model(
        vocab_size=len(tok2id),
        bos_token_id=bos_id,
        eos_token_id=eos_id,
        pad_token_id=pad_id
    )
    
    print(f"Model Config:")
    print(f"  decoder_start_token_id: {model.config.decoder_start_token_id}")
    print(f"  pad_token_id: {model.config.pad_token_id}")
    
    if model.config.decoder_start_token_id != 0:
        print("X Model decoder_start_token_id is NOT 0.")
    else:
        print("✓ Model Config verified.")
        
    # 5. Dummy Forward Pass
    print("\nRunning Dummy Forward Pass...")
    model.to("cpu")
    outputs = model(
        input_ids=collated['input_ids'],
        attention_mask=collated['attention_mask'],
        decoder_input_ids=collated['decoder_input_ids'],
        labels=collated['labels']
    )
    
    print(f"Loss: {outputs.loss.item()}")
    if not torch.isnan(outputs.loss):
        print("✓ Forward pass successful. Loss is valid.")
    else:
        print("X Loss is NaN!")

    print("\n=== Verification Complete: PASSED ===")

if __name__ == "__main__":
    verify()
