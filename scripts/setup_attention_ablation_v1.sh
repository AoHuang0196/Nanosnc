# file: bench/Nanosnc_v2/scripts/setup_attention_ablation_v1.sh

#!/bin/bash

# 设置工作目录基础路径
WORK_DIR="bench/Nanosnc_v2"
CONFIG_BASE="${WORK_DIR}/configs/attention"
RUN_SCRIPT="${WORK_DIR}/scripts/run_attention_ablation_v1.sh"

# 定义 Attention 全连接层维度的消融参数空间
ATTN_DIMS=(16 32 64 128)

echo ">>> 开始生成 Attention 模块一维消融实验配置文件..."

# 初始化执行脚本并创建必要的输出日志与检查点目录
mkdir -p "${WORK_DIR}/scripts"
echo "#!/bin/bash" > ${RUN_SCRIPT}
echo "mkdir -p ${WORK_DIR}/checkpoints/attention" >> ${RUN_SCRIPT}
echo "mkdir -p ${WORK_DIR}/results/attention" >> ${RUN_SCRIPT}
echo "mkdir -p ${WORK_DIR}/logs/train/attention" >> ${RUN_SCRIPT}
echo "" >> ${RUN_SCRIPT}

# 遍历一维参数空间
for dim in "${ATTN_DIMS[@]}"; do
    
    TARGET_DIR="${CONFIG_BASE}/${dim}"
    
    # 1. 创建独立的配置文件夹
    mkdir -p ${TARGET_DIR}
    
    # 2. 生成 global_config.yaml (承袭通用训练超参数)
    cat <<EOF > ${TARGET_DIR}/global_config.yaml
# Data Configuration
data:
  max_reads: 128
  
# Data Preprocessing Logic
preprocess:
  feature_dim: 8
  kmer_size: 5
  adapter_head: 70
  adapter_tail: 83

# Universal Training Hyperparameters
train:
  batch_size: 64
  learning_rate: 0.001
  min_lr: 0.00001
  warmup_epochs: 5
  epochs: 100
  pos_weight: 1.0
  random_seed: 42
  device: "cuda:0"      
  early_stop_patience: 10
EOF

    # 3. 生成 model_config.yaml (固定最优前级 CNN 与 LSTM 参数，动态注入 fc_hidden_dim)
    cat <<EOF > ${TARGET_DIR}/model_config.yaml
layers:
  cnn_out_channels: 8
  cnn_kernel_size: 5
  lstm_hidden_dim: 32
  lstm_layers: 2
  fc_hidden_dim: ${dim}
  dropout_rate: 0.5
EOF

    echo "已生成配置目录: ${TARGET_DIR}"

    # 4. 追加训练执行命令到自动化运行脚本
    cat <<EOF >> ${RUN_SCRIPT}
nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \\
    --config_dir bench/Nanosnc_v2/configs/attention/${dim} \\
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \\
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \\
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \\
    --early_stop --patience 10 \\
    --output_dir bench/Nanosnc_v2/checkpoints/attention/${dim} \\
    --out_label bench/Nanosnc_v2/results/attention/${dim}.csv \\
    > bench/Nanosnc_v2/logs/train/attention/${dim}.log 2>&1 &

EOF
done

# 赋予自动化运行脚本可执行权限
chmod +x ${RUN_SCRIPT}

echo ">>> 脚本执行完毕！"
echo ">>> 批量运行脚本已就绪: ${RUN_SCRIPT}"