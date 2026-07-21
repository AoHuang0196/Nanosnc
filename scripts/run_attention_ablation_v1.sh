#!/bin/bash
mkdir -p bench/Nanosnc_v2/checkpoints/attention
mkdir -p bench/Nanosnc_v2/results/attention
mkdir -p bench/Nanosnc_v2/logs/train/attention

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/attention/16 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/attention/16 \
    --out_label bench/Nanosnc_v2/results/attention/16.csv \
    > bench/Nanosnc_v2/logs/train/attention/16.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/attention/32 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/attention/32 \
    --out_label bench/Nanosnc_v2/results/attention/32.csv \
    > bench/Nanosnc_v2/logs/train/attention/32.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/attention/64 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/attention/64 \
    --out_label bench/Nanosnc_v2/results/attention/64.csv \
    > bench/Nanosnc_v2/logs/train/attention/64.log 2>&1 &

nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/attention/128 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/attention/128 \
    --out_label bench/Nanosnc_v2/results/attention/128.csv \
    > bench/Nanosnc_v2/logs/train/attention/128.log 2>&1 &

