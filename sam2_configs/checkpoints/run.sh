#!/bin/bash -l
module load miniforge cuda/11.8 cudnn/8.7.0_cuda11.x
source activate sam2
export PYTHONUNBUFFERED=1
export TORCHDYNAMO_DISABLE=1
export TORCHINDUCTOR_DISABLE=1

# 工作目录
BASE_DIR="/HOME/scw7164/run/cc/swin_d"
cd "$BASE_DIR" || exit 1

# 让 Python 能找到 SAM2-UNet-main 里的 sam2_configs 包
export PYTHONPATH="/HOME/scw7164/run/cc/swin_d:${PYTHONPATH}"

# 路径检查（防手滑）
CFG_NAME="sam2_hiera_t"
CKPT="/HOME/scw7164/run/cc/swin_d/sam2_configs/checkpoints/sam2/sam2_hiera_tiny.pt"
[ -f "$CKPT" ] || { echo "Checkpoint not found: $CKPT"; exit 2; }
[ -f "/HOME/scw7164/run/cc/swin_d/sam2_configs/${CFG_NAME}.yaml" ] || { echo "Config not found: ${CFG_NAME}.yaml"; exit 3; }


# 开跑（注意 config 只写名字，不带 .yaml）
python -u train_sam2in.py \
  --config "${CFG_NAME}" \
  --hiera_path "${CKPT}" \
  --use_lora