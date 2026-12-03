#!/usr/bin/env python3
import json
import os
import glob
import sys

# Configuration
DATASET_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "ckt_dataset")
INDEX_FILE = "index.jsonl"
SUBDIRS = ["images", "metadata", "netlists"]

def check_integrity():
    print(f"Running integrity checks for dataset in: {DATASET_DIR}")
    print("-" * 60)
    
    errors = []
    checks_passed = []
    
    # 1. Load Index
    index_path = os.path.join(DATASET_DIR, INDEX_FILE)
    if not os.path.exists(index_path):
        print(f"CRITICAL ERROR: {INDEX_FILE} not found!")
        sys.exit(1)
        
    print(f"Loading {INDEX_FILE}...")
    
    index_ids = set()
    duplicate_ids = []
    index_entries = []
    
    with open(index_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if not line.strip(): continue
            try:
                entry = json.loads(line)
                cid = entry.get('id')
                if not cid:
                    errors.append(f"Line {i}: Missing 'id' field")
                    continue
                
                if cid in index_ids:
                    duplicate_ids.append(cid)
                else:
                    index_ids.add(cid)
                
                index_entries.append(entry)
            except json.JSONDecodeError:
                errors.append(f"Line {i}: Invalid JSON")

    # Check 2: Duplicate IDs
    if duplicate_ids:
        errors.append(f"Found {len(duplicate_ids)} duplicate IDs in index: {duplicate_ids[:5]}...")
    else:
        checks_passed.append("No duplicate IDs in index.")

    print(f"Total unique index entries: {len(index_ids)}")

    # 3. Check file existence for each index entry
    missing_files = 0
    empty_files = 0
    
    # We need to handle relative paths in index. 
    # The index usually contains paths like "ckt_dataset/images/..." or just "images/..."
    # Since this script is INSIDE ckt_dataset, we need to adjust checking logic.
    # If path starts with "ckt_dataset/", we strip it or go up one level. 
    # Actually, simplest is to resolve relative to the dataset root or parent.
    # Let's see current path structure:
    # index.jsonl contains "ckt_dataset/images/file.png"
    # script is in "ckt_dataset/"
    # So "ckt_dataset/images/file.png" relative to script dir would look for "ckt_dataset/ckt_dataset/images..." which is wrong.
    # checking logic: if path starts with ckt_dataset/, we assume it's relative to the PARENT of this script directory.
    
    parent_dir = os.path.dirname(DATASET_DIR)
    
    for entry in index_entries:
        cid = entry['id']
        for key in ['image', 'netlist', 'metadata']:
            rel_path = entry.get(key)
            if not rel_path:
                errors.append(f"ID {cid}: Missing '{key}' path")
                continue
            
            # Construct absolute path
            # Assuming paths in index are like "ckt_dataset/images/foo.png"
            # and we are in "/.../ckt_dataset"
            # so full path is "parent_dir" + "rel_path"
            full_path = os.path.join(parent_dir, rel_path)
            
            if not os.path.exists(full_path):
                missing_files += 1
                # Limit garbage output
                if missing_files <= 5:
                    errors.append(f"ID {cid}: Missing file for {key}: {rel_path}")
            elif os.path.getsize(full_path) == 0:
                empty_files += 1
                if empty_files <= 5:
                    errors.append(f"ID {cid}: Empty file for {key}: {rel_path}")

    if missing_files == 0:
        checks_passed.append("All files referenced in index exist.")
    else:
        errors.append(f"Total missing files referenced in index: {missing_files}")

    if empty_files == 0:
        checks_passed.append("No zero-byte files found among indexed files.")
    else:
        errors.append(f"Found {empty_files} zero-byte files.")

    # 4. Check subfolder consistency (Orphans)
    for subdir in SUBDIRS:
        subdir_path = os.path.join(DATASET_DIR, subdir)
        if not os.path.isdir(subdir_path):
            errors.append(f"Directory missing: {subdir}")
            continue
            
        files_on_disk = glob.glob(os.path.join(subdir_path, "*"))
        files_on_disk = [f for f in files_on_disk if os.path.isfile(f) and not os.path.basename(f).startswith('.')]
        
        count_on_disk = len(files_on_disk)
        
        if count_on_disk != len(index_ids):
            errors.append(f"Count mismatch in '{subdir}': Index has {len(index_ids)}, Disk has {count_on_disk}")
        else:
            checks_passed.append(f"Count match for '{subdir}': {count_on_disk} files.")

        # Check for orphans (files on disk not in index)
        # To do this efficiently, we need to map disk paths to expected index paths or extract IDs from filenames
        # Assuming filename format ckt_XXXXXX.ext
        orphans = 0
        for fpath in files_on_disk:
            fname = os.path.basename(fpath)
            # Try to extract ID: ckt_12345.png -> ckt_12345
            # This is heuristics based, but robust enough for this dataset
            fid = os.path.splitext(fname)[0]
            if fid not in index_ids:
                orphans += 1
                if orphans <= 5:
                    errors.append(f"Orphaned file in {subdir}: {fname} (ID {fid} not in index)")
        
        if orphans == 0:
            checks_passed.append(f"No orphaned files in '{subdir}'.")
        else:
            errors.append(f"Total orphaned files in '{subdir}': {orphans}")

    print("-" * 60)
    print("Checks Performed:")
    for check in checks_passed:
        print(f" [OK] {check}")
    
    if errors:
        print("\nERRORS FOUND:")
        for err in errors:
            print(f" [X] {err}")
        print("\nDataset Integrity Check: FAILED")
        sys.exit(1)
    else:
        print("\nDataset Integrity Check: PASSED - All OK")
        sys.exit(0)

if __name__ == "__main__":
    check_integrity()
