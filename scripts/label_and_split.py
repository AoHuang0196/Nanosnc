import pandas as pd
import argparse
import numpy as np
import pysam
import os
import sys
from sklearn.model_selection import train_test_split

def get_args():
    parser = argparse.ArgumentParser(description="Label index features & Site-level Split")
    parser.add_argument('-i', '--index', required=True, help="Input index.csv")
    parser.add_argument('-g', '--gt', required=True, help="GT CSV (#ref,pos,rate)")
    parser.add_argument('-r', '--reference', required=True, help="Reference FASTA")
    parser.add_argument('-o', '--output', required=True, help="Output dataset_index.csv")
    parser.add_argument('-m', '--mode', choices=['split', 'holdout'], default='split', 
                        help="split (8:1:1 train/val/test) or holdout (100% test)")
    parser.add_argument('-s', '--split_ratio', default="8:1:1", help="Ratio Train:Val:Test")
    parser.add_argument('-c', '--min_cov', type=int, default=10, help="Minimum coverage to keep site")
    # Using float for ratio to allow dynamic sampling, defaults to keeping 20x negatives compared to positives
    parser.add_argument('-n', '--neg_ratio', type=float, default=20.0, 
                        help="Downsample negatives to this multiple of positives. Enter 0 to keep all negatives")
    parser.add_argument('-seed', '--random_seed', type=int, default=42, help="Random seed for reproducibility")
    return parser.parse_args()

def main():
    args = get_args()
    np.random.seed(args.random_seed)

    print(f"--- Label and Split ---")
    print(f"Mode: {args.mode.upper()}")
    print(f"Min Coverage: {args.min_cov}")

    # 1. Load reference lengths for end truncations
    print("Loading reference lengths...")
    with pysam.FastaFile(args.reference) as fa:
        len_map = {ref: fa.get_reference_length(ref) for ref in fa.references}

    # 2. Load Index and basic filtering
    print(f"Filtering biological regions [70, L-84] and coverage >= {args.min_cov}...")
    df_idx = pd.read_csv(args.index)
    initial_sites = len(df_idx)

    # Filter coverage
    df_idx = df_idx[df_idx['n_reads'] >= args.min_cov].copy()

    # Filter biological ends
    def is_in_bio_region(row):
        L = len_map.get(row['transcript_id'], 0)
        return 70 <= row['transcript_position'] <= (L - 84)

    df_filtered = df_idx[df_idx.apply(is_in_bio_region, axis=1)].copy()
    
    print(f"Sites remaining after depth & bio-region filtering: {len(df_filtered)} / {initial_sites}")

    if len(df_filtered) == 0:
        print("ERROR: No sites passed filtering criteria.")
        sys.exit(1)

    # 3. Labeling with Ground Truth
    print("Matching ground truth labels...")
    df_filtered['match_key'] = df_filtered['transcript_id'].str.split('_').str[0] + "_" + df_filtered['transcript_position'].astype(str)
    
    df_gt = pd.read_csv(args.gt, comment='#', names=['ref', 'pos', 'rate'])
    df_gt['match_key'] = df_gt['ref'].str.split('_').str[0] + "_" + (df_gt['pos'] - 1 + 70).astype(str)
    gt_keys = set(df_gt['match_key'].unique())
    
    df_filtered['label'] = df_filtered['match_key'].apply(lambda x: 1 if x in gt_keys else 0)
    df_filtered.drop(columns=['match_key'], inplace=True)

    pos_df = df_filtered[df_filtered['label'] == 1]
    neg_df = df_filtered[df_filtered['label'] == 0]
    num_pos = len(pos_df)
    num_neg = len(neg_df)
    print(f"Before downsampling: Positive Sites: {num_pos}, Negative Sites: {num_neg}")

    # 4. Mode Logic
    if args.mode == 'holdout':
        print(f"HOLDOUT Mode: Assigning 100% of {len(df_filtered)} sites to Test set.")
        df_filtered['set_type'] = 'Test'
        final_df = df_filtered
        
    elif args.mode == 'split':
        # Downsample Negatives to prevent class imbalance from crushing MIL and saving training time
        if args.neg_ratio > 0 and num_pos > 0:
            target_neg = int(num_pos * args.neg_ratio)
            if target_neg < num_neg:
                print(f"Downsampling negatives to 1:{args.neg_ratio} ratio -> target negative sites: {target_neg}")
                neg_df = neg_df.sample(n=target_neg, random_state=args.random_seed)
            else:
                print(f"Requested negative ratio ({target_neg}) exceeds available negatives ({num_neg}). Using all.")
        else:
            print("No negative downsampling applied.")

        # Re-combine downsampled dataset
        df_ml = pd.concat([pos_df, neg_df]).reset_index(drop=True)
        
        # Parse split ratio (e.g. "8:1:1")
        ratios = [float(x) for x in args.split_ratio.split(':')]
        assert len(ratios) == 3, "Split ratio must have 3 parts (e.g., 8:1:1)"
        r_sum = sum(ratios)
        test_pct = ratios[2] / r_sum
        val_pct_of_remain = ratios[1] / (ratios[0] + ratios[1])

        print(f"Stratified Splitting into Train/Val/Test with ratio {args.split_ratio}...")
        
        # Fallback if there are too few samples for stratification
        stratify_col = df_ml['label']
        # check if any class has less than 2 samples
        if (df_ml['label'].value_counts() < 2).any():
            print("Warning: A class has too few instances for stratify. Disabling stratify.")
            stratify_col = None

        try:
            # First split off the Test set
            X_temp, X_test, y_temp, y_test = train_test_split(
                df_ml, df_ml['label'], test_size=test_pct, stratify=stratify_col, random_state=args.random_seed
            )
            
            # Recalculate temp stratify group
            stratify_temp = X_temp['label']
            if (X_temp['label'].value_counts() < 2).any(): stratify_temp = None

            # Split remaining into Train and Val
            X_train, X_val, _, _ = train_test_split(
                X_temp, y_temp, test_size=val_pct_of_remain, stratify=stratify_temp, random_state=args.random_seed
            )
        except ValueError as e:
            print(f"Error during splitting: {e}. Fallback to non-stratified.")
            X_temp, X_test = train_test_split(df_ml, test_size=test_pct, random_state=args.random_seed)
            X_train, X_val = train_test_split(X_temp, test_size=val_pct_of_remain, random_state=args.random_seed)

        # Annotate
        X_train = X_train.copy(); X_train['set_type'] = 'Train'
        X_val = X_val.copy();     X_val['set_type'] = 'Val'
        X_test = X_test.copy();   X_test['set_type'] = 'Test'
        
        final_df = pd.concat([X_train, X_val, X_test]).sort_values(by=['transcript_id', 'transcript_position'])

    # 5. Save and Summary
    final_df.to_csv(args.output, index=False)
    
    print("\n" + "="*50)
    print("FINAL DATASET SUMMARY (Site-Level)")
    print("="*50)
    stat_rows = []
    for s_type in ['Train', 'Val', 'Test']:
        sub = final_df[final_df['set_type'] == s_type]
        if len(sub) == 0: continue
        
        pos_sites = len(sub[sub['label'] == 1])
        neg_sites = len(sub[sub['label'] == 0])
        total_sites = len(sub)
        
        # Read volume calculation purely for informational logging
        avg_reads = round(sub['n_reads'].mean(), 1)
        
        stat_rows.append({
            'Set': s_type,
            'Total Sites': total_sites,
            'Pos Sites': pos_sites,
            'Neg Sites': neg_sites,
            'Pos Ratio (%)': f"{(pos_sites/total_sites)*100:.2f}%",
            'Avg Bag Size': avg_reads
        })

    stat_df = pd.DataFrame(stat_rows)
    print(stat_df.to_string(index=False))
    print("="*50)
    print(f"Successfully saved to: {args.output}\n")

if __name__ == "__main__":
    main()
