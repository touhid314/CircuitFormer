#!/usr/bin/env python3
import json
import random
import argparse
import os

def sample_metadata(index_path, output_path, sample_size=100, seed=None):
    if not os.path.exists(index_path):
        print(f"Error: Index file not found at {index_path}")
        return

    print(f"Reading index: {index_path}")
    train_entries = []
    
    # 1. Collect all train entries
    with open(index_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line)
                # Only sample from TRAIN split
                if data.get('split') == 'train':
                    train_entries.append(data)
            except json.JSONDecodeError:
                continue

    total_train = len(train_entries)
    print(f"Found {total_train} valid 'train' entries.")
    
    if total_train < sample_size:
        print(f"Warning: requested {sample_size} samples but only {total_train} entries available. Taking all.")
        sample_size = total_train

    # 2. Random sample
    if seed is not None:
        random.seed(seed)
    
    sampled = random.sample(train_entries, sample_size)
    
    # 3. Extract Metadata and Write
    dataset_root = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "ckt_dataset")
    # If using absolute paths or relative to execution, adjust:
    # We will assume index paths are relative to dataset parent directory (dsmaker).
    # IF script is run from ckt_dataset, we need to go up one level to find files if path is "ckt_dataset/..."?
    # Actually, simpler: read the metadata file listed in the index entry.
    
    # Resolve root dir: assume index contains paths relative to CWD of user who ran dsmaker scripts?
    # Usually "ckt_dataset/metadata/..."
    # The user executes this script. We can try to resolve paths intelligently.
    # If script is in ckt_dataset/ and run as ./create_test_sample.py
    # and paths in index are ckt_dataset/metadata/file.json
    # Then full path is ../ckt_dataset/metadata/file.json from script dir.
    # OR relative to script CWD.
    
    print(f"Writing sample metadata to {output_path}...")
    
    with open(output_path, 'w', encoding='utf-8') as f_out:
        for entry in sampled:
            meta_rel_path = entry.get('metadata')
            if not meta_rel_path:
                print(f"Skipping ID {entry.get('id')}: No metadata path.")
                continue
                
            # Try to resolve file path
            # 1. As absolute
            # 2. Relative to current working directory
            # 3. Relative to dataset root (parent of this script)
            
            meta_path = meta_rel_path
            
            # If running from inside ckt_dataset, but path starts with ckt_dataset/
            # we might need to go ".."
            # Let's simplify: check existence
            if not os.path.exists(meta_path):
                # Try parent relative
                parent_rel = os.path.join(os.path.dirname(dataset_root), meta_rel_path) # ../../dsmaker/ckt_dataset/...
                # Wait, dataset_root is /.../ckt_dataset
                # path is ckt_dataset/metadata/...
                # One level up from ckt_dataset is dsmaker. 
                # dsmaker/ckt_dataset/metadata... IS valid.
                check_path = os.path.join(os.path.dirname(dataset_root), meta_rel_path)
                if os.path.exists(check_path):
                    meta_path = check_path
                else:
                    # Maybe simpler? if path is 'ckt_dataset/...' and we are inside 'ckt_dataset'?
                    # relative path would be 'metadata/...' (strip first component)
                    parts = meta_rel_path.split(os.sep)
                    if len(parts) > 1 and parts[0] == 'ckt_dataset':
                         check_path_2 = os.path.join(dataset_root, *parts[1:])
                         if os.path.exists(check_path_2):
                             meta_path = check_path_2

            if not os.path.exists(meta_path):
                 print(f"Error: Metadata file not found for {entry.get('id')} at {meta_path}")
                 continue
                 
            try:
                with open(meta_path, 'r', encoding='utf-8') as f_meta:
                    meta_content = json.load(f_meta)
                    
                desc = meta_content.get('desc', "No description")
                names = meta_content.get('names', [])
                
                # Read Netlist Content
                netlist_content = "Netlist file not found"
                nl_rel_path = entry.get('netlist')
                if nl_rel_path:
                    # Resolve netlist path similar to metadata
                    nl_path = nl_rel_path
                    if not os.path.exists(nl_path):
                         check_path = os.path.join(os.path.dirname(dataset_root), nl_rel_path)
                         if os.path.exists(check_path): nl_path = check_path
                         else:
                            parts = nl_rel_path.split(os.sep)
                            if len(parts) > 1 and parts[0] == 'ckt_dataset':
                                 check_path_2 = os.path.join(dataset_root, *parts[1:])
                                 if os.path.exists(check_path_2): nl_path = check_path_2
                    
                    if os.path.exists(nl_path):
                        with open(nl_path, 'r', encoding='utf-8', errors='ignore') as f_nl:
                            netlist_content = f_nl.read().strip()
                
                f_out.write(f"ID: {entry.get('id')}\n")
                f_out.write(f"Names: {', '.join(names)}\n")
                f_out.write(f"Description: {desc}\n")
                f_out.write("Ground Truth Netlist:\n")
                f_out.write("```spice\n")
                f_out.write(f"{netlist_content}\n")
                f_out.write("```\n")
                f_out.write("-" * 40 + "\n")
                
            except Exception as e:
                print(f"Error checking metadata for {entry.get('id')}: {e}")

    print("Done.")

if __name__ == "__main__":
    # Default output path relative to script directory
    default_output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_sample_metadata.txt")
    
    parser = argparse.ArgumentParser(description="Sample test set metadata from index.")
    parser.add_argument("--index", default="sim_valid_filtered_index.jsonl", help="Input index filename (in ckt_dataset)")
    parser.add_argument("--output", default=default_output, help="Output text file")
    parser.add_argument("--coount", type=int, default=100, help="Number of samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Resolve absolute paths assuming running from ckt_dataset or parent
    # Default to assuming script is run from ckt_dataset if no path info given
    script_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data", "ckt_dataset")
    
    # If input path is just filename, prepend script dir
    if not os.path.dirname(args.index):
        index_full_path = os.path.join(script_dir, args.index)
    else:
        index_full_path = args.index
        
    sample_metadata(index_full_path, args.output, args.coount, args.seed)
