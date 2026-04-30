#!/bin/bash

# --- 1. 环境配置 ---
# 确保你在 AirQualityBench 目录下运行
export CUDA_VISIBLE_DEVICES=0 # 或者通过参数指定

# --- 2. 实验参数设定 ---
MODEL="astgcn"
STEP=18
W_IN=24
W_OUT=18
BATCH_SIZE=2     # Transformer类模型较占用显存
LR=0.001
EPOCHS=50
OUTPUT_ROOT="./outputs"
LOG_DIR="./logs"
# 实验目录（如果是第一次跑，可以先不填 RESUME）
# RESUME_DIR="./outputs/stgcn_in24_out24_step6_0319_0800"
RESUME_DIR=""

# --- 3. 逻辑判断与启动 ---
if [ -n "$RESUME_DIR" ]; then
    echo "🔄 恢复训练模式：检测到断点目录 $RESUME_DIR"
    echo "注意：恢复模式下，--model, --step 等参数将自动适配旧实验配置"
else
    echo "🆕 全新训练模式：模型 $MODEL, 步长 $STEP"
    mkdir -p $OUTPUT_ROOT
fi

# 创建日志目录
mkdir -p $LOG_DIR

# --- 3. 启动命令 ---
echo "------------------------------------------------"
echo "Starting AirQuality Training: $MODEL"
echo "Step: $STEP, Window: $W_IN -> $W_OUT"
echo "Log file: ${LOG_DIR}/${MODEL}_${W_IN}_${W_OUT}.log"
echo "------------------------------------------------"

# 使用 nohup 运行并保存日志
nohup python main.py \
    --model $MODEL \
    --step $STEP \
    --w_in $W_IN \
    --w_out $W_OUT \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --epochs $EPOCHS \
    --output_dir $OUTPUT_ROOT \
    --gpu 0 \
    --resume_dir "$RESUME_DIR" \
    > ${LOG_DIR}/${MODEL}_${W_IN}_${W_OUT}.log 2>&1 &

echo "Experiment started at $(date)"
echo "PID: $!"
