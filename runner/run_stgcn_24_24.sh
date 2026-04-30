#!/bin/bash

# --- 1. 环境配置 ---
# 确保你在 AirQualityBench 目录下运行
# export CUDA_VISIBLE_DEVICES=0 # 或者通过参数指定

# --- 2. 实验参数设定 ---
MODEL="stgcn"
STEP=1
W_IN=24
W_OUT=24
BATCH_SIZE=32     # A100 建议 128 起步
LR=0.001
EPOCHS=50
OUTPUT_ROOT="./outputs"
# 实验目录（如果是第一次跑，可以先不填 RESUME）
# RESUME_DIR="./outputs/stgcn_in24_out24_step6_0319_0800"
RESUME_DIR="/workspace/xuxing/codes/AirQualityBench/outputs/stgcn_in24_out24_step1_0319_0900"

# --- 3. 逻辑判断与启动 ---
if [ -n "$RESUME_DIR" ]; then
    echo "🔄 恢复训练模式：检测到断点目录 $RESUME_DIR"
    echo "注意：恢复模式下，--model, --step 等参数将自动适配旧实验配置"
else
    echo "🆕 全新训练模式：模型 $MODEL, 步长 $STEP"
    mkdir -p $OUTPUT_ROOT
fi
# --- 3. 启动命令 ---
echo "------------------------------------------------"
echo "Starting AirQuality Training: $MODEL"
echo "Step: $STEP, Window: $W_IN -> $W_OUT"
echo "------------------------------------------------"

# 创建输出目录
mkdir -p $OUTPUT_ROOT

# 使用 python 运行并实时输出
python main.py \
    --model $MODEL \
    --step $STEP \
    --w_in $W_IN \
    --w_out $W_OUT \
    --batch_size $BATCH_SIZE \
    --lr $LR \
    --epochs $EPOCHS \
    --output_dir $OUTPUT_ROOT \
    --gpu 0 \
    --resume_dir "$RESUME_DIR"

echo "Experiment finished at $(date)"