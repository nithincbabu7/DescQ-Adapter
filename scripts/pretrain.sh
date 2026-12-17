#!/bin/bash
# Pretrains each module on TaobaoVD-GC (all labels) and tests it there.
# Usage: bash scripts/pretrain.sh            (MODULES="reranker_head" to train only some modules)
set -e
cd "$(dirname "$0")/.."
source scripts/common.sh
DATASET=TaobaoVD-GC

for MODULE in $MODULES; do
  if [ "$MODULE" = qualivision ]; then
    OUT="$PWD/results/$DATASET/full/S_00/$EXP_NAME/qualivision"
    python QualiVision/scripts/train.py --model vjepa --dataset $DATASET --flat \
      --epochs 10 --batch-size 2 --lr 2e-4 --output "$OUT"
    python QualiVision/scripts/evaluate.py --model vjepa --dataset $DATASET --flat \
      --checkpoint "$OUT/vjepa_best.pt" --output "$OUT" --batch-size 1
  else
    FEATURE=$(feature_of $MODULE)
    python qformer_video_train.py --train_dataset $DATASET --train_mode full \
      --additional_features $FEATURE --exp_name $EXP_NAME
  fi
done
