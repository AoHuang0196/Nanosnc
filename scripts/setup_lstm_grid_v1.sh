
# 设置工作目录基础路径
WORK_DIR="bench/Nanosnc_v2"
CONFIG_BASE="${WORK_DIR}/configs/hidden_dim"
RUN_SCRIPT="${WORK_DIR}/scripts/run_lstm_grid_v1.sh"

# 定义网格搜索的参数空间
DIMS=(16 32 64 128)
LAYERS=(1 2 3)

echo ">>> 开始生成 LSTM 网格搜索配置文件..."

# 初始化执行脚本并创建必要的输出目录
mkdir -p "${WORK_DIR}/scripts"
echo "#!/bin/bash" > ${RUN_SCRIPT}
echo "mkdir -p ${WORK_DIR}/checkpoints/hidden_dim" >> ${RUN_SCRIPT}
echo "mkdir -p ${WORK_DIR}/results/hidden_dim" >> ${RUN_SCRIPT}
echo "mkdir -p ${WORK_DIR}/logs/train/hidden_dim" >> ${RUN_SCRIPT}
echo "" >> ${RUN_SCRIPT}

# 遍历参数矩阵
for dim in "${DIMS[@]}"; do
    for layer in "${LAYERS[@]}"; do
        
        CONF="${dim}_${layer}"
        TARGET_DIR="${CONFIG_BASE}/${CONF}"
        
        # 1. 创建配置文件夹
        mkdir -p ${TARGET_DIR}
        
        # 2. 生成 global_config.yaml (静态参数)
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

        # 3. 生成 model_config.yaml (动态注入 dim 和 layer)
        cat <<EOF > ${TARGET_DIR}/model_config.yaml
layers:
  cnn_out_channels: 8
  cnn_kernel_size: 5
  lstm_hidden_dim: ${dim}
  lstm_layers: ${layer}
  fc_hidden_dim: 64
  dropout_rate: 0.5
EOF

        echo "已生成配置: ${TARGET_DIR}"

        # 4. 追加训练命令到执行脚本
        cat <<EOF >> ${RUN_SCRIPT}
nohup python bench/Nanosnc_v2/scripts/run_train_v9.py \\
    --config_dir bench/Nanosnc_v2/configs/hidden_dim/${CONF} \\
    --info_path bench/Nanosnc_v2/data_preparation/rep2/dataset_index.csv \\
    --data_csv_path bench/Nanosnc_v2/data_preparation/rep2/data.csv \\
    --norm_path bench/Nanosnc_v2/data_preparation/rep2/norm_factors.csv \\
    --early_stop --patience 10 \\
    --output_dir bench/Nanosnc_v2/checkpoints/hidden_dim/${CONF} \\
    --out_label bench/Nanosnc_v2/results/hidden_dim/${CONF}.csv \\
    > bench/Nanosnc_v2/logs/train/hidden_dim/${CONF}.log 2>&1 &

EOF
    done
done

# 赋予执行权限
chmod +x ${RUN_SCRIPT}

echo ">>> 所有配置文件已生成完毕！"
echo ">>> 批量运行脚本已生成至: ${RUN_SCRIPT}"
echo ">>> 注意：执行该脚本将同时提交多个后台任务至 cuda:0，请注意显存容量限制。"