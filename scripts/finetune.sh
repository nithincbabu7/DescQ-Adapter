#!/bin/bash
# Finetunes the pretrained modules on few labels, tests them, and combines their predictions.
# Usage: bash scripts/finetune.sh [train_mode] [split]
#   DATASETS="CRAVE-DB" MODULES="reranker_head" bash scripts/finetune.sh t0200_v0050 0
#   PRETRAINED_DIR: folder with gemma_desc_qformer.pth, reranker_head.pth, qualivision.pt (and prompt_qformer.pth)
set -e
cd "$(dirname "$0")/.."
source scripts/common.sh
TRAIN_MODE="${1:-t0200_v0050}"
SPLIT="${2:-0}"
DATASETS="${DATASETS:-T2VQA-DB CRAVE-DB VideoFeedback AIGVE-60K DynamicEval_FA}"
PRETRAINED_DIR="${PRETRAINED_DIR:-checkpoint/TaobaoVD-GC/full/S_00}"
S=$(printf '%02d' "$SPLIT")

for DATASET in $DATASETS; do
  for MODULE in $MODULES; do
    if [ "$MODULE" = qualivision ]; then
      OUT="$PWD/results/$DATASET/$TRAIN_MODE/S_$S/$EXP_NAME/qualivision"
      python QualiVision/scripts/train.py --model vjepa --dataset $DATASET --label label_$TRAIN_MODE --split split_$S \
        --epochs 10 --batch-size 2 --lr 2e-4 --resume "$PRETRAINED_DIR/qualivision.pt" --output "$OUT"
      python QualiVision/scripts/evaluate.py --model vjepa --dataset $DATASET \
        --checkpoint "$OUT/vjepa_best.pt" --output "$OUT" --batch-size 1
    else
      FEATURE=$(feature_of $MODULE)
      python qformer_video_train.py --train_dataset $DATASET --train_mode $TRAIN_MODE --split $SPLIT \
        --additional_features $FEATURE --exp_name $EXP_NAME \
        --pretrained_model_path "$PRETRAINED_DIR/$MODULE.pth" \
        --num_iterations 1000 --lwca_warmup_iter 50 --iter_val_freq 50
    fi
  done
  if [ "$MODULES" = "gemma_desc_qformer reranker_head qualivision" ]; then
    python fuse_predictions.py --dataset $DATASET --train_mode $TRAIN_MODE --split $SPLIT --exp_name $EXP_NAME
  fi
done
