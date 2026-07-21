
## 提取特征[v8]
<!-- 特征提取脚本：
一、输入
输入：event文件，路径参数--eventalign，格式为：
contig	position	reference_kmer	read_name	strand	event_index	event_level_mean	event_stdv	event_length	model_kmer	model_mean	model_stdv	standardized_level	start_idx	end_idx	samples
t00000001_28S-rRNA	6	GACGA	b36d2816-4e5a-4ba8-987e-eed69425f152	t	1	68.80	3.464	0.00200	GACGA	69.52	3.00	-0.21	11283	11291	74.7359,64.9434,69.1617,73.5307,64.0395,66.2993,69.3124,68.4085
t00000001_28S-rRNA	7	ACGAC	b36d2816-4e5a-4ba8-987e-eed69425f152	t	2	87.94	4.894	0.00275	ACGAC	93.41	3.00	-1.58	11272	11283	80.6115,84.9804,79.4062,89.6507,83.0219,93.5677,92.6638,95.2249,91.0066,88.5961,88.5961
...

输入：bam文件，路径参数--bam，格式为标准.bam文件格式

输入：ref文件，路径参数--reference，格式为标准.fa文件格式

输入：修饰标签文件，路径参数--ground_truth，格式为：
#ref,position,rate
t00060683_mature-tRNA-Thr-TGT_CCA_end,16,0.9185
t00008099_mature-tRNA-Glu-CTC_CCA_end;mature-tRNA-Glu-TTC_CCA_end,15,0.9375
...

二、处理与设置
1. 参数--motif指定提取的特定motif，如：--motif NNCNN 或者 NNANN,NNCNN等
2. 参数-t指定线程
3. 参数--min_reads指定覆盖该位点的Read数最小阈值，不满足直接过滤，如：--min_reads 10
4. 参数--max_reads指定覆盖该位点的Read数最大阈值，满足时按照顺序抽取阈值条read，其余过滤，如：--max_reads 1000
5. 参数--max_reads和--max_reads需同时满足

三、输出
输出：文件夹，路径参数--feature_dir，格式为：
/path/to/work_dir/
├── data.csv           # 41维特征包 (包含你设计的嵌套结构)
├── index.csv           # 字节偏移索引 (用于 Dataloader 快速读取)
├── read_id.csv        # 索引与Read Name的映射 (用于 Per-read 推理)
└── norm_factors.csv   # 每个特征位的均值标准差 (用于模型输入归一化)

data.csv的格式为：
ref,position,ground_truth_label,coverage,kmer,fetures
xx,20,0,11,TGCAC,[[41维],[41维],...]
...
index.csv的格式为：
transcript_id,transcript_position,gound_truth_ratio,start,end,n_reads
t00000006_5.8S-rRNA,11,x,0,2588,36
t00000006_5.8S-rRNA,16,x,2588,55319,728
t00000006_5.8S-rRNA,28,x,55319,124218,946
...
read_id.csv的格式为:
index,read_id
101.0,read_id_xxxx
102.0,read_id_yyyy
...
norm_factors.csv的格式为:
motif,global_mean,global_std
CGCGA,[40维],[40维]
...

模型张量结构：
每个修饰位点作为一个<包>，形状为：(n_reads, 41)。
索引范围,对应位置,特征明细
0-7, i-2, "[mean, std, med, dw, bq, mis, ins, del]"
8-15, i-1, "[mean, std, med, dw, bq, mis, ins, del]"
16-23, i, 目标位点的 8 维核心特征
24-31, i+1, "[mean, std, med, dw, bq, mis, ins, del]"
32-39, i+2, "[mean, std, med, dw, bq, mis, ins, del]"
40, Read Index, 用于追溯原始 Read ID

终端打印输出提取进度，格式为：
>>> Eventalign Path: /path/to/event.file
>>> Min Reads Filter: 10
>>> Max Reads Cap: 500
>>> Using 48 processes for parallel extraction.

>>> Step 1: Building Read-ID Mapping...
...
[进度条: 100%|██████████| 1477/1477 [00:05<00:00, 250.21it/s]]
>>> Loaded 59130 event entries from file.

>>> Step 2: Processing Transcripts and Site Alignment...
...
[进度条: 100%|██████████| 403/403 [01:12<00:00, 5.56it/s]]

>>> Feature Prep Finished.
Total Instances (Reads): 124508
Summary of Processing Status:
- SUCCESS: 8452       # 成功提取特征的位点数
- FILTER_MIN_READS: 1205 # 因覆盖度低于 10 被过滤的位点数
- KEY_ERROR_MAP: 42    # 因为比对坐标或索引缺失导致失败的位点数
- MOTIF_MISMATCH: 15

>>> Global Normalization Factors Calculated: /path/to/norm_factors.json
-->
<!-- 测试脚本

echo "t00060683_mature-tRNA-Thr-TGT_CCA_end" > bench/Nanosnc_v2/test/small_tx_list.txt

samtools view -b -h \
    bench/1_preprocessing/Mus_rep2/align/wt.bam \
    "t00060683_mature-tRNA-Thr-TGT_CCA_end" \
    > bench/Nanosnc_v2/test/wt_small.bam

samtools index bench/Nanosnc_v2/test/wt_small.bam

samtools faidx bench/1_preprocessing/Mus_rep2/ref/ref_CTR_0.05_with_adapter.fa \
    "t00060683_mature-tRNA-Thr-TGT_CCA_end" \
    > bench/Nanosnc_v2/test/ref_small.fa

head -n 1 bench/1_preprocessing/Mus_rep2/event/event_rep2.txt > bench/Nanosnc_v2/test/event_small.txt

grep -w "t00060683_mature-tRNA-Thr-TGT_CCA_end" \
    bench/1_preprocessing/Mus_rep2/event/event_rep2.txt \
    >> bench/Nanosnc_v2/test/event_small.txt

python bench/Nanosnc_v2/scripts/extract_feature_v3.py \
    --eventalign bench/Nanosnc_v2/test/event_small.txt \
    --bam bench/Nanosnc_v2/test/wt_small.bam \
    --reference bench/Nanosnc_v2/test/ref_small.fa \
    --ground_truth bench/ground_truth_site/m5C_gt_rate.csv \
    --threads 64 \
    --motif NNCNN \
    --min_reads 10 \
    --max_reads 500 \
    --feature_dir bench/Nanosnc_v2/test/data_pre
-->
``` rep1
nohup python bench/Nanosnc_v2/scripts/extract_feature.py \
    --eventalign bench/1_preprocessing/Mus_rep1/event/event_rep1.txt \
    --bam bench/1_preprocessing/Mus_rep1/align/wt.bam \
    --reference bench/1_preprocessing/Mus_rep1/ref/ref_rep1.fa \
    --ground_truth bench/ground_truth_site/m5C_gt_rate.csv \
    --threads 64 \
    --motif NNCNN \
    --min_reads 10 \
    --max_reads 1000 \
    --feature_dir bench/Nanosnc_v2/data_preparation/rep1 \
    > bench/Nanosnc_v2/logs/extract_feature_rep1.log 2>&1 &
```
``` rep2
nohup python bench/Nanosnc_v2/scripts/extract_feature.py \
    --eventalign bench/1_preprocessing/Mus_rep2/event/event_rep2.txt \
    --bam bench/1_preprocessing/Mus_rep2/align/wt.bam \
    --reference bench/1_preprocessing/Mus_rep2/ref/ref_CTR_0.05_with_adapter.fa \
    --ground_truth bench/ground_truth_site/m5C_gt_rate.csv \
    --threads 64 \
    --motif NNCNN \
    --min_reads 10 \
    --max_reads 1000 \
    --feature_dir bench/Nanosnc_v2/data_preparation/rep2 \
    > bench/Nanosnc_v2/logs/extract_feature_rep2.log 2>&1 &
```
<!-- IVT数据暂时不考虑
``` unmod-short-Curlcake
nohup python bench/Nanosnc_v2/scripts/extract_feature.py \
    --eventalign bench/1_preprocessing/short_Curlcake_unmod/event/event_unmod.txt \
    --bam bench/1_preprocessing/short_Curlcake_unmod/align/wt.bam \
    --reference bench/1_preprocessing/short_Curlcake_unmod/ref/short-Curlcake.fa \
    --ground_truth ???? \
    --threads 64 \
    --motif NNCNN \
    --min_reads 10 \
    --max_reads 1000 \
    --feature_dir bench/Nanosnc_v2/data_preparation/unmod_short_Curlcake \
    > bench/Nanosnc_v2/logs/extract_feature_unmod_short_Curlcake.log 2>&1 &
```
``` m5C-short-Curlcake

``` 
-->
<!-- 测试
python bench/Nanosnc_v2/scripts/compare_reps.py --rep1_index bench/Nanosnc_v2/data_preparation/rep1/index.csv --rep2_index bench/Nanosnc_v2/data_preparation/rep2/index.csv --gt bench/ground_truth_site/m5C_gt_rate.csv --cov_threshold 10 --output bench/Nanosnc_v2/data_preparation/comparison_cov10.txt
-->

## 划分数据集[v2]
``` rep2
python bench/Nanosnc_v2/scripts/label_and_split.py \
    --index bench/Nanosnc_v2/data_preparation/rep2/index.csv \
    --gt bench/ground_truth_site/m5C_gt_rate.csv \
    --reference bench/1_preprocessing/Mus_rep2/ref/ref_CTR_0.05_with_adapter.fa \
    --output bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --mode split --min_cov 10 --neg_ratio 20 -seed 42
```
``` rep2-test
python bench/Nanosnc_v2/scripts/label_and_split.py \
    --index bench/Nanosnc_v2/data_preparation/rep2/index.csv \
    --gt bench/ground_truth_site/m5C_gt_rate.csv \
    --reference bench/1_preprocessing/Mus_rep2/ref/ref_CTR_0.05_with_adapter.fa \
    --output bench/Nanosnc_v2/data_preparation/rep2/dataset_index_test.csv \
    --mode holdout --min_cov 10 --neg_ratio 0
```
``` rep1
python bench/Nanosnc_v2/scripts/label_and_split.py \
    --index bench/Nanosnc_v2/data_preparation/rep1/index.csv \
    --gt bench/ground_truth_site/m5C_gt_rate.csv \
    --reference bench/1_preprocessing/Mus_rep1/ref/ref_rep1.fa \
    --output bench/Nanosnc_v2/data_preparation/rep1/dataset_index.csv \
    --mode holdout --min_cov 10 --neg_ratio 0
```

## 训练[v9]
<!-- lr=0.01
nohup python bench/Nanosnc_v2/scripts/run_train_v6.py \
    --config_dir bench/Nanosnc_v2/configs/learning_rate/0.01 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --output_dir bench/Nanosnc_v2/checkpoints/learning_rate/0.01 \
    --bag_subsample \
    > bench/Nanosnc_v2/logs/train/learning_rate/0.01_subsample.log 2>&1 &
-->
<!-- lr=0.001
nohup python bench/Nanosnc_v2/scripts/run_train_v6.py \
    --config_dir bench/Nanosnc_v2/configs/learning_rate/0.001 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --output_dir bench/Nanosnc_v2/checkpoints/learning_rate/0.001 \
    --bag_subsample \
    > bench/Nanosnc_v2/logs/train/learning_rate/0.001_subsample.log 2>&1 & 
-->
<!-- lr=0.0001
nohup python bench/Nanosnc_v2/scripts/run_train_v6.py \
    --config_dir bench/Nanosnc_v2/configs/learning_rate/0.0001 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --output_dir bench/Nanosnc_v2/checkpoints/learning_rate/0.0001 \
    --bag_subsample \
    > bench/Nanosnc_v2/logs/train/learning_rate/0.0001_subsample.log 2>&1 &
 -->
<!-- kernel=1
nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/kernel/1 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/kernel/1 \
    --out_label bench/Nanosnc_v2/results/train_label/kernel/1.csv \
    > bench/Nanosnc_v2/logs/train/kernel/1.log 2>&1 &
-->
<!-- kernel=3
nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/kernel/3 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/kernel/3 \
    --out_label bench/Nanosnc_v2/results/train_label/kernel/3.csv \
    > bench/Nanosnc_v2/logs/train/kernel/3.log 2>&1 &
-->
<!-- kernel=5
nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/kernel/5 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/kernel/5 \
    --out_label bench/Nanosnc_v2/results/train_label/kernel/5.csv \
    > bench/Nanosnc_v2/logs/train/kernel/5.log 2>&1 &
-->
<!-- kernel=7
nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \
    --config_dir bench/Nanosnc_v2/configs/kernel/7 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --early_stop --patience 10 \
    --output_dir bench/Nanosnc_v2/checkpoints/kernel/7 \
    --out_label bench/Nanosnc_v2/results/train_label/kernel/7.csv \
    > bench/Nanosnc_v2/logs/train/kernel/7.log 2>&1 &
-->

<!-- fc_hidden_dim=64
nohup python bench/Nanosnc_v2/scripts/run_train.py \
    --config_dir bench/Nanosnc_v2/configs/attention/64 \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --output_dir bench/Nanosnc_v2/checkpoints/attention/64 \
    --out_label bench/Nanosnc_v2/results/attention/64.csv \
    > bench/Nanosnc_v2/logs/train/attention/64.log 2>&1 &
-->

nohup bash bench/Nanosnc_v2/scripts/setup_lstm_grid_v1.sh > bench/Nanosnc_v2/logs/train/hidden_dim/bash.log 2>&1 &

nohup bash bench/Nanosnc_v2/scripts/run_lstm_grid_v1.sh > bench/Nanosnc_v2/logs/train/hidden_dim/bash_run.log 2>&1 &

## 预测[]
<!-- 
python bench/Nanosnc_v2/scripts/run_predict_v1.py \
    --config_dir bench/Nanosnc_v2/configs/attention/64 \
    --model_path bench/Nanosnc_v2/checkpoints/attention/64/best_auprc_model.pt \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --read_id_path bench/Nanosnc_v2/data_preparation/rep2/read_id.csv \
    --output_dir bench/Nanosnc_v2/results/predict/rep2 \
    --evaluate \
    --set_type Test \
    --site_proba_threshold 0.7572

python bench/Nanosnc_v2/scripts/run_predict_v1.py \
    --config_dir bench/Nanosnc_v2/configs/attention/64 \
    --model_path bench/Nanosnc_v2/checkpoints/attention/64/best_auprc_model.pt \
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index_test.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \
    --read_id_path bench/Nanosnc_v2/data_preparation/rep2/read_id.csv \
    --output_dir bench/Nanosnc_v2/results/predict/rep2 \
    --evaluate \
    --set_type Test \
    --site_proba_threshold 0.7572

python bench/Nanosnc_v2/scripts/run_predict_v1.py \
    --config_dir bench/Nanosnc_v2/configs/attention/64 \
    --model_path bench/Nanosnc_v2/checkpoints/attention/64/best_auprc_model.pt \
    --info_path bench/Nanosnc_v2/data_preparation/rep1/dataset_index.csv \
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep1/data.csv \
    --norm_path bench/Nanosnc_v2/data_preparation/rep1/norm_factors.csv \
    --read_id_path bench/Nanosnc_v2/data_preparation/rep1/read_id.csv \
    --output_dir bench/Nanosnc_v2/results/predict/rep1 \
    --evaluate \
    --site_proba_threshold 0.7572
-->





