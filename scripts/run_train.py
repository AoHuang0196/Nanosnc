import argparse
import yaml
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from core.train import start_training 

def get_args():
    parser = argparse.ArgumentParser(description="Nanosnc MIL Training (V9 Early Stopping Integration)")
    
    parser.add_argument('--config_dir', required=True, help="Path to config directory where model_config.yaml sits")
    parser.add_argument('--info_path', required=True, help="Dataset index CSV")
    parser.add_argument('--data_csv_path', required=True, help="Data CSV features file")
    parser.add_argument('--norm_path', required=True, help="Normalization factors CSV")
    parser.add_argument('--output_dir', required=True, help="Output directory for checkpoints")
    parser.add_argument('--seed', type=int, default=42, help="Global random seed")
    parser.add_argument('--out_label', type=str, default=None, help="Explicit file path to output the training metrics CSV")
    parser.add_argument('--early_stop', action='store_true', help="Enable early stopping based on Validation AUPRC")
    parser.add_argument('--patience', type=int, default=15, help="Number of epochs with no improvement after which training will be stopped")
    
    return parser.parse_args()

def seed_everything(seed=42):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

if __name__ == "__main__":
    args = get_args()
    seed_everything(args.seed)
    
    with open(os.path.join(args.config_dir, "global_config.yaml"), 'r') as f:
        config = yaml.safe_load(f)
    with open(os.path.join(args.config_dir, "model_config.yaml"), 'r') as f:
        config.update(yaml.safe_load(f))
    
    if 'data' not in config: config['data'] = {}
    config['data']['info_path'] = args.info_path
    config['data']['data_csv_path'] = args.data_csv_path
    config['data']['norm_path'] = args.norm_path
    config['data']['bag_subsample'] = True

    start_training(
        config=config, 
        output_dir=args.output_dir, 
        seed=args.seed, 
        out_label=args.out_label,
        early_stop=args.early_stop,
        patience=args.patience
    )