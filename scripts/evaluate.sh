#!/bin/bash
# Tests released checkpoints and combines their predictions.
# Usage: bash scripts/evaluate.sh [train_mode] [split]
#   Reads checkpoint/<dataset>/<train_mode>/S_<split>/{gemma_desc_qformer.pth,reranker_head.pth,qualivision.pt}
set -e
cd "$(dirname "$0")/.."
source scripts/common.sh
TRAIN_MODE="${1:-t0200_v0050}"
S=$(printf '%02d' "${2:-0}")
DATASETS="${DATASETS:-T2VQA-DB CRAVE-DB VideoFeedback AIGVE-60K DynamicEval_FA}"

for DATASET in $DATASETS; do
  CKPT="checkpoint/$DATASET/$TRAIN_MODE/S_$S"
  OUT="$PWD/results/$DATASET/$TRAIN_MODE/S_$S/$EXP_NAME"
  for MODULE in $MODULES; do
    if [ "$MODULE" = qualivision ]; then
      python QualiVision/scripts/evaluate.py --model vjepa --dataset $DATASET \
        --checkpoint "$CKPT/qualivision.pt" --output "$OUT/qualivision" --batch-size 1
    else
      FEATURE=$(feature_of $MODULE)
      python qformer_video_eval.py --model_loc "$CKPT/$MODULE.pth" --datasets $DATASET \
        --additional_features $FEATURE --output_dir "$OUT/$MODULE"
    fi
  done
  if [ "$MODULES" = "gemma_desc_qformer reranker_head qualivision" ]; then
    python fuse_predictions.py --dataset $DATASET --train_mode $TRAIN_MODE --split ${2:-0} --exp_name $EXP_NAME
  fi
done
