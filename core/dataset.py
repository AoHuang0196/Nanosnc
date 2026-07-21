import torch
import csv
import ast
import random
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import sys

csv.field_size_limit(sys.maxsize)

class NanosncDataset(Dataset):
    def __init__(self, config, set_type='Train'):
        self.set_type = set_type
        
        d_cfg = config['data']
        self.max_reads = d_cfg.get('max_reads', 128)
        self.bag_subsample = d_cfg.get('bag_subsample', False)
        
        self.info = pd.read_csv(d_cfg['info_path'], header=0)
        
        if self.set_type is not None:
            self.info = self.info[self.info['set_type'] == self.set_type].reset_index(drop=True)
            print(f">>> Mode [{self.set_type}]: Loaded {len(self.info)} structured sites.")
        else:
            print(f">>> Mode [Full Predict]: Loaded {len(self.info)} sites.")
            
        self.data_csv_path = d_cfg['data_csv_path']
        
        self.base_feat_dim = 8
        
        norm_df = pd.read_csv(d_cfg['norm_path'])
        self.norm_dict_mean = {}
        self.norm_dict_std = {}
        
        for _, row in norm_df.iterrows():
            motif = row['motif']
            mean_vec = np.zeros(self.base_feat_dim, dtype=np.float32)
            std_vec = np.ones(self.base_feat_dim, dtype=np.float32)
            
            parsed_mean = ast.literal_eval(row['signal_mean'])
            parsed_std = ast.literal_eval(row['signal_std'])
            
            valid_len = min(len(parsed_mean), self.base_feat_dim)
            mean_vec[:valid_len] = parsed_mean[:valid_len]
            std_vec[:valid_len] = parsed_std[:valid_len]
            
            self.norm_dict_mean[motif] = mean_vec
            self.norm_dict_std[motif] = std_vec

    def __len__(self):
        return len(self.info)

    def __getitem__(self, idx):
        row = self.info.iloc[idx]
        start_byte = int(row['start'])
        
        with open(self.data_csv_path, 'r') as f:
            f.seek(start_byte)
            line = f.readline()
            csv_row = next(csv.reader([line]))
            
            kmers = csv_row[4].split('|')
            features = ast.literal_eval(csv_row[5])
        
        label = int(row['label'])
        raw_reads = features
        raw_num = len(raw_reads)
        
        N_actual = min(raw_num, self.max_reads)
        
        if self.set_type == 'Train' and self.bag_subsample:
            p = np.random.uniform(0.5, 1.0)
            target_num = max(5, int(N_actual * p))
            target_num = min(target_num, N_actual)
            
            if target_num > 0:
                sampled_indices = np.random.choice(raw_num, target_num, replace=False)
                sampled = [raw_reads[i] for i in sampled_indices]
            else:
                sampled = []
        else:
            if self.set_type in ['Train', 'Val']:
                random.shuffle(raw_reads)
            sampled = raw_reads[:N_actual]
            
        seq_len = len(kmers) 
        
        means = np.zeros((seq_len, self.base_feat_dim), dtype=np.float32)
        stds = np.ones((seq_len, self.base_feat_dim), dtype=np.float32)
        
        for i, km in enumerate(kmers):
            if km in self.norm_dict_mean:
                means[i, :] = self.norm_dict_mean[km]
                stds[i, :] = self.norm_dict_std[km]

        sampled_features = []
        sampled_ids = []
        for r in sampled:
            sampled_ids.append(r[-1])
            sampled_features.append(r[:-1])
            
        sampled_arr = np.array(sampled_features, dtype=np.float32).reshape(-1, seq_len, self.base_feat_dim)
        
        sampled_arr = (sampled_arr - means) / (stds + 1e-8)
        
        N = sampled_arr.shape[0]
        
        padded_reads = np.zeros((self.max_reads, seq_len, self.base_feat_dim), dtype=np.float32)
        if N > 0:
            padded_reads[:N] = sampled_arr
            
        mask = np.zeros((self.max_reads,), dtype=bool)
        mask[:N] = True
        
        padded_ids = sampled_ids + [-1] * (self.max_reads - N)
        
        return torch.FloatTensor(padded_reads), torch.FloatTensor([label]), torch.BoolTensor(mask), torch.LongTensor(padded_ids)