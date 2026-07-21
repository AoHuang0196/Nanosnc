#!/usr/bin/env python3
import os
import argparse
import pandas as pd
import numpy as np

def get_args():
    parser = argparse.ArgumentParser(description="Data Profiling & Intersection between Replicates")
    parser.add_argument('--rep1_index', required=True, help="Path to rep1 index.csv")
    parser.add_argument('--rep2_index', required=True, help="Path to rep2 index.csv")
    parser.add_argument('--gt', required=True, help="Path to ground truth CSV")
    parser.add_argument('--cov_threshold', type=int, default=10, help="Min coverage threshold")
    parser.add_argument('--output', required=True, help="Output summary text file")
    return parser.parse_args()

def main():
    args = get_args()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Load GT
    gt_df = pd.read_csv(args.gt, comment='#', names=['ref', 'pos', 'rate'])
    # GT processing: pos is 1-based in original file
    # extract_feature_v3.py added 69 for 0-based + adapter offset (pos - 1 + 70 = pos + 69)
    # The 'transcript_position' in index.csv is exactly this value.
    gt_df['match_key'] = gt_df['ref'].str.split('_').str[0] + "_" + (gt_df['pos'] + 69).astype(str)
    gt_set = set(gt_df['match_key'].unique())

    # Some old scripts might output string with index name, handle cleanly:
    def load_and_filter(index_path, name):
        try:
            df = pd.read_csv(index_path)
            if df.empty:
                return df
            
            # Check if columns are standard
            if 'transcript_id' not in df.columns or 'n_reads' not in df.columns:
                print(f"Warning: {name} columns {df.columns} not as expected.")
                
            # Filter by coverage
            df = df[df['n_reads'] >= args.cov_threshold]
            
            # Create match key exactly as GT matching (Ref base ID + Position)
            df['match_key'] = df['transcript_id'].str.split('_').str[0] + "_" + df['transcript_position'].astype(str)
            # Label
            df['label'] = df['match_key'].apply(lambda x: 1 if x in gt_set else 0)
            return df
        except Exception as e:
            print(f"Error loading {name}: {e}")
            return pd.DataFrame()

    df1 = load_and_filter(args.rep1_index, "Rep1")
    df2 = load_and_filter(args.rep2_index, "Rep2")

    pos1 = set(df1[df1['label'] == 1]['match_key']) if not df1.empty else set()
    neg1 = set(df1[df1['label'] == 0]['match_key']) if not df1.empty else set()

    pos2 = set(df2[df2['label'] == 1]['match_key']) if not df2.empty else set()
    neg2 = set(df2[df2['label'] == 0]['match_key']) if not df2.empty else set()

    common_pos = pos1.intersection(pos2)
    common_neg = neg1.intersection(neg2)
    union_pos = pos1.union(pos2)

    with open(args.output, 'w') as f:
        def log(msg):
            print(msg)
            f.write(msg + "\n")

        log("="*60)
        log("DATASET PROFILING AND INTERSECTION SUMMARY")
        log("="*60)
        log(f"Coverage Threshold       : >= {args.cov_threshold}")
        log(f"Total Bio GT Mod Sites   : {len(gt_set)}")
        log("-" * 60)
        
        log("[Rep1 Stats]")
        log(f"Total Valid Sites Extracted : {len(df1)}")
        log(f"Matched Pos Sites         : {len(pos1)}")
        log(f"Background Neg Sites      : {len(neg1)}")
        log("-" * 60)
        
        log("[Rep2 Stats]")
        log(f"Total Valid Sites Extracted : {len(df2)}")
        log(f"Matched Pos Sites         : {len(pos2)}")
        log(f"Background Neg Sites      : {len(neg2)}")
        log("-" * 60)
        
        log("[Intersection Analysis]")
        log(f"Common Pos Sites (Intersect): {len(common_pos)}")
        log(f"Union  Pos Sites (Either)   : {len(union_pos)}")
        log(f"Common Neg Sites (Intersect): {len(common_neg)}")
        if len(gt_set) > 0:
            log(f"GT Coverage Rate (Union)    : {(len(union_pos)/len(gt_set)*100):.2f}%")
            log(f"GT Coverage Rate (Intersect): {(len(common_pos)/len(gt_set)*100):.2f}%")
        log("="*60)

if __name__ == "__main__":
    main()
