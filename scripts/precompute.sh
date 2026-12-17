#!/bin/bash
# Precomputes everything the Q-Former and reranker modules need for one dataset.
# Usage: bash scripts/precompute.sh <dataset> [train_mode] [split]
set -e
cd "$(dirname "$0")/.."
ARGS="--dataset ${1:?dataset name} --train_mode ${2:-full} --splits ${3:-0}"

python qformer_video_features.py $ARGS
python extract_reranker_embeddings.py $ARGS
python generate_descriptions.py $ARGS
