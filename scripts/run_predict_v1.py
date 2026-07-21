import os
import sys
import yaml
import torch
import argparse
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score

# 确保核心模块路径正确
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.dataset import NanosncDataset
from core.model import NanosncMIL

def get_args():
    parser = argparse.ArgumentParser(description="Nanosnc2 Dual-level Prediction Pipeline (v2)")
    parser.add_argument('--config_dir', required=True, help="Path to config directory containing yaml configurations")
    parser.add_argument('--model_path', required=True, help="Path to trained model state dict (.pt)")
    parser.add_argument('--info_path', required=True, help="Path to dataset index CSV file")
    parser.add_argument('--data_csv_path', required=True, help="Path to data CSV features file")
    parser.add_argument('--norm_path', required=True, help="Path to normalization factors CSV")
    parser.add_argument('--read_id_path', required=True, help="Path to read_id.csv for indexing mapping")
    parser.add_argument('--output_dir', required=True, help="Directory to output inference results")
    parser.add_argument('--batch_size', type=int, default=16, help="Batch size for inference")
    parser.add_argument('--threads', type=int, default=4, help="Number of workers for data loading")
    
    # 核心评估与过滤参数
    parser.add_argument('--set_type', type=str, default=None, help="Filter dataset by set_type (e.g., 'Test', 'Train', 'Val'). Default is None (evaluate all).")
    parser.add_argument('--evaluate', action='store_true', help="Enable evaluation against ground truth labels")
    parser.add_argument('--site_proba_threshold', type=float, default=0.5, help="Fixed probability threshold for site-level classification")
    return parser.parse_args()

def main():
    args = get_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. 加载配置字典
    with open(os.path.join(args.config_dir, "global_config.yaml"), 'r') as f:
        config = yaml.safe_load(f)
    with open(os.path.join(args.config_dir, "model_config.yaml"), 'r') as f:
        config.update(yaml.safe_load(f))

    # 路径参数注入
    if 'data' not in config:
        config['data'] = {}
    config['data']['info_path'] = args.info_path
    config['data']['data_csv_path'] = args.data_csv_path
    config['data']['norm_path'] = args.norm_path
    config['data']['bag_subsample'] = False  # 预测时强制关闭子采样

    # 2. 加载 Read ID 映射字典
    print(">>> Loading Read ID mapping tables...")
    try:
        read_id_df = pd.read_csv(args.read_id_path)
        read_id_dict = dict(zip(read_id_df['index'].astype(int), read_id_df['read_id'].astype(str)))
    except Exception as e:
        print(f"Error loading read_id mapping: {e}")
        sys.exit(1)

    # 3. 初始化数据引擎与过滤逻辑
    print("\n>>> Initializing NanosncDataset Data Engine...")
    if args.set_type is not None:
        print(f"    [Filter ON] Target set_type: '{args.set_type}'")
    else:
        print(f"    [Filter OFF] Evaluating FULL dataset.")
        
    dataset = NanosncDataset(config, set_type=args.set_type)
    
    if len(dataset) == 0:
        print(f"\n[Warning] No sites found matching set_type='{args.set_type}'. Please check your index file.")
        sys.exit(0)
        
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.threads)

    # 4. 加载模型架构与权重
    device = torch.device(config['train']['device'] if torch.cuda.is_available() else 'cpu')
    print(f">>> Initializing NanosncMIL Model on device: {device}")
    model = NanosncMIL(config).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()

    site_results = []
    read_results = []
    global_sample_counter = 0

    print("\n>>> Executing Dual-level forward inference...")
    with torch.no_grad():
        for batch_idx, (reads, labels, mask, padded_ids) in enumerate(loader):
            reads = reads.to(device)
            mask = mask.to(device)
            
            # 调用 forward 函数并要求同时返回 read_probs
            bag_logits, read_logits = model(reads, mask, return_read_probs=True)
            
            site_probs = torch.sigmoid(bag_logits).cpu().numpy()
            read_probs = torch.sigmoid(read_logits).cpu().numpy()
            
            current_batch_size = reads.size(0)
            mask_np = mask.cpu().numpy()
            padded_ids_np = padded_ids.cpu().numpy()

            for b in range(current_batch_size):
                idx = global_sample_counter
                global_sample_counter += 1
                
                row = dataset.info.iloc[idx]
                tx_id = str(row['transcript_id'])
                tx_pos = int(row['transcript_position'])
                gt_label = int(row['label']) if 'label' in row else -1
                
                b_mask = mask_np[b]
                b_padded_ids = padded_ids_np[b]
                b_read_probs = read_probs[b]
                
                valid_reads_count = int(np.sum(b_mask))
                
                # 记录 Site 级别预测结果
                site_res = {
                    'transcript_id': tx_id,
                    'transcript_position': tx_pos,
                    'n_reads': valid_reads_count,
                    'probability_modified': float(site_probs[b])
                }
                if args.evaluate:
                    site_res['ground_truth'] = gt_label
                site_results.append(site_res)
                
                # 记录 Read 级别预测结果
                for r_idx in range(len(b_mask)):
                    if not b_mask[r_idx]:
                        continue
                    r_id_int = int(b_padded_ids[r_idx])
                    r_id_str = read_id_dict.get(r_id_int, f"unknown_read_{r_id_int}")
                    
                    read_results.append({
                        'transcript_id': tx_id,
                        'transcript_position': tx_pos,
                        'read_id': r_id_str,
                        'probability_modified': float(b_read_probs[r_idx])
                    })
                    
            if (batch_idx + 1) % max(1, len(loader)//5) == 0 or (batch_idx + 1) == len(loader):
                progress = int(100. * (batch_idx + 1) / len(loader))
                print(f"    - Inference Progress: {progress:3d}% ({batch_idx + 1}/{len(loader)})")

    # 5. 保存多层级结果并排序
    print("\n>>> Formatting and saving inference outputs...")
    
    site_df = pd.DataFrame(site_results)
    site_df = site_df.sort_values(by=['transcript_id', 'transcript_position']).reset_index(drop=True)
    site_path = os.path.join(args.output_dir, f"data.site_proba{'_'+args.set_type if args.set_type else ''}.csv")
    site_df.to_csv(site_path, index=False)
    
    read_df = pd.DataFrame(read_results)
    read_df = read_df.sort_values(by=['transcript_id', 'transcript_position', 'read_id']).reset_index(drop=True)
    read_path = os.path.join(args.output_dir, f"data.indiv_proba{'_'+args.set_type if args.set_type else ''}.csv")
    read_df.to_csv(read_path, index=False)

    print(f"    - Site-level results saved to: {site_path}")
    print(f"    - Read-level results saved to: {read_path}")

    # 6. 如果激活评估参数，执行测试集指标判定
    if args.evaluate:
        print("\n" + "="*60)
        print(f"PER-SITE PERFORMANCE EVALUATION REPORT (Subset: {args.set_type if args.set_type else 'ALL'})")
        print("="*60)
        
        y_true = site_df['ground_truth'].values
        y_prob = site_df['probability_modified'].values
        
        if len(np.unique(y_true)) > 1:
            auroc = roc_auc_score(y_true, y_prob)
            auprc = average_precision_score(y_true, y_prob)
        else:
            print("Warning: Only one class present in ground truth labels. AUROC/AUPRC cannot be calculated.")
            auroc, auprc = float('nan'), float('nan')
            
        y_pred = (y_prob >= args.site_proba_threshold).astype(int)
        
        acc = accuracy_score(y_true, y_pred)
        pre = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        print(f"Classification Threshold : {args.site_proba_threshold}")
        print(f"Total Evaluated Sites    : {len(site_df)}")
        print(f"Positive / Negative Sites: {np.sum(y_true == 1)} / {np.sum(y_true == 0)}")
        print("-" * 60)
        print(f"Site AUROC               : {auroc:.4f}")
        print(f"Site AUPRC               : {auprc:.4f}")
        print(f"Site Accuracy            : {acc:.4f}")
        print(f"Site Precision           : {pre:.4f}")
        print(f"Site Recall              : {rec:.4f}")
        print(f"Site F1-Score            : {f1:.4f}")
        print("="*60 + "\n")

    print(">>> Inference pipeline executed successfully.")

if __name__ == "__main__":
    main()