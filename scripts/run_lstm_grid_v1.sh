#!/bin/bash
mkdir -p bench/Nanosnc_v2/checkpoints/hidden_dim
mkdir -p bench/Nanosnc_v2/results/hidden_dim
mkdir -p bench/Nanosnc_v2/logs/train/hidden_dim

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/16_1 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/16_1 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/16_1.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/16_1.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/16_2 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/16_2 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/16_2.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/16_2.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/16_3 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/16_3 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/16_3.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/16_3.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/32_1 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/32_1 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/32_1.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/32_1.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/32_2 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/32_2 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/32_2.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/32_2.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/32_3 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/32_3 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/32_3.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/32_3.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/64_1 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/64_1 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/64_1.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/64_1.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/64_2 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/64_2 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/64_2.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/64_2.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/64_3 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/64_3 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/64_3.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/64_3.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/128_1 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/128_1 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/128_1.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/128_1.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/128_2 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/128_2 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/128_2.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/128_2.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/128_3 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/128_3 \
    --out_label bench/Nanosnc_v2/results/hidden_dim/128_3.csv \
    > bench/Nanosnc_v2/logs/train/hidden_dim/128_3.log 2>&1 &

