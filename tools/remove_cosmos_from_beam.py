#!/usr/bin/env python3
"""
Script to remove Cosmos attention objects from BEAM features.

This script:
1. Loads all .npz files from the input BEAM features directory
2. Changes agents_mask values from 2 to 1 (removing attention object marking)
3. Keeps all other tensor values unchanged
4. Saves modified files to the output directory
"""

import os
import argparse
import glob
import numpy as np
from pathlib import Path
from tqdm import tqdm


def modify_beam_features(input_dir: str, output_dir: str, verbose: bool = True):
    """
    Modify BEAM feature .npz files to remove Cosmos attention objects.
    
    Args:
        input_dir: Directory containing input BEAM feature .npz files
        output_dir: Directory to save modified .npz files
        verbose: Whether to print progress information
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all .npz files in input directory (recursive)
    input_files = []
    for ext in ['*.npz']:
        input_files.extend(glob.glob(os.path.join(input_dir, '**', ext), recursive=True))
    input_files = sorted(input_files)
    
    if len(input_files) == 0:
        print(f"ERROR: No .npz files found in {input_dir}")
        return
    
    print(f"Found {len(input_files)} BEAM feature files to process")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    
    # Statistics
    total_files = 0
    modified_files = 0
    error_files = 0
    total_agents_2 = 0
    
    # Process each file
    for input_path in tqdm(input_files, desc="Processing files"):
        try:
            # Load the .npz file
            data = np.load(input_path)
            
            # Get relative path to maintain directory structure
            rel_path = os.path.relpath(input_path, input_dir)
            output_path = os.path.join(output_dir, rel_path)
            
            # Create output subdirectory if needed
            output_subdir = os.path.dirname(output_path)
            if output_subdir:
                os.makedirs(output_subdir, exist_ok=True)
            
            # Check if agents_mask exists
            if 'agents_mask' not in data:
                # If no agents_mask, just copy the file as-is
                if verbose:
                    print(f"  WARNING: {rel_path} has no 'agents_mask', copying as-is")
                np.savez_compressed(output_path, **{key: data[key] for key in data.keys()})
                total_files += 1
                continue
            
            # Get agents_mask
            agents_mask = data['agents_mask']
            
            # Count how many values are 2 (before modification)
            count_2 = np.sum(agents_mask == 2)
            
            if count_2 > 0:
                # Modify: change all 2's to 1's
                agents_mask_modified = agents_mask.copy()
                agents_mask_modified[agents_mask_modified == 2] = 1
                
                # Verify modification
                count_2_after = np.sum(agents_mask_modified == 2)
                count_1_after = np.sum(agents_mask_modified == 1)
                count_0_after = np.sum(agents_mask_modified == 0)
                
                if count_2_after > 0:
                    print(f"  ERROR: {rel_path} still has {count_2_after} values of 2 after modification!")
                    error_files += 1
                    continue
                
                total_agents_2 += count_2
                modified_files += 1
                
                if verbose:
                    print(f"  Modified {rel_path}: {count_2} values changed from 2 to 1 "
                          f"(now: {count_0_after} zeros, {count_1_after} ones)")
            else:
                # No 2's to modify, but still process to ensure output directory structure
                agents_mask_modified = agents_mask
                if verbose:
                    print(f"  No modification needed for {rel_path} (no agents_mask=2 found)")
            
            # Save all data with modified agents_mask
            # Get all keys from the original file
            save_dict = {}
            for key in data.keys():
                if key == 'agents_mask':
                    save_dict[key] = agents_mask_modified
                else:
                    save_dict[key] = data[key]
            
            # Save compressed .npz file
            np.savez_compressed(output_path, **save_dict)
            
            total_files += 1
            
        except Exception as e:
            print(f"  ERROR processing {input_path}: {e}")
            error_files += 1
            continue
    
    # Print summary
    print("\n" + "="*80)
    print("Summary:")
    print(f"  Total files processed: {total_files}")
    print(f"  Files with modifications (had agents_mask=2): {modified_files}")
    print(f"  Total agents_mask values changed from 2 to 1: {total_agents_2}")
    print(f"  Files with errors: {error_files}")
    print(f"  Output directory: {output_dir}")
    print("="*80)


def parse_args():
    parser = argparse.ArgumentParser(
        description='Remove Cosmos attention objects from BEAM features by changing agents_mask=2 to 1'
    )
    parser.add_argument(
        '--input-dir',
        type=str,
        default='outputs/beam_features_tiny',
        help='Input directory containing BEAM feature .npz files'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/beam_features_tiny_remove_cosmos',
        help='Output directory for modified BEAM feature .npz files'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed progress information'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Validate input directory
    if not os.path.isdir(args.input_dir):
        print(f"ERROR: Input directory does not exist: {args.input_dir}")
        return
    
    # Process files
    modify_beam_features(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        verbose=args.verbose
    )
    
    print("\nDone!")


if __name__ == '__main__':
    main()

