#!/bin/bash
# Downloads the models used by DescQ-Adapter into ./checkpoint/. Run from the repository root.
#
#   bash checkpoint/download.sh TaobaoVD-GC             # pretrained model
#   bash checkpoint/download.sh T2VQA-DB CRAVE-DB       # one or more finetuned models
#   bash checkpoint/download.sh all                     # all six models
#   bash checkpoint/download.sh descriptions            # precomputed Gemma descriptions
#
# Each model folder is 2.8 GB. Qwen3-VL-Reranker-2B is downloaded together with the first model.
set -e

DESCQ_REPO="NithinC/DescQ-Adapter"
MODELS="TaobaoVD-GC T2VQA-DB CRAVE-DB VideoFeedback AIGVE-60K DynamicEval_FA"

usage() {
  echo "Usage: bash checkpoint/download.sh <name> [<name> ...]"
  echo "Names: $MODELS all descriptions"
  exit 1
}

[ $# -gt 0 ] || usage
SELECTED=""
DESCRIPTIONS=0
for NAME in "$@"; do
  case " $MODELS " in
    *" $NAME "*) SELECTED="$SELECTED $NAME"; continue ;;
  esac
  case "$NAME" in
    all) SELECTED="$MODELS" ;;
    descriptions) DESCRIPTIONS=1 ;;
    *) echo "Unknown name: $NAME"; usage ;;
  esac
done

if [ -n "$SELECTED" ]; then
  hf download Qwen/Qwen3-VL-Reranker-2B --local-dir ./checkpoint/Qwen3-VL-Reranker-2B
  for NAME in $SELECTED; do
    hf download "$DESCQ_REPO" --include "$NAME/*" --local-dir ./checkpoint
  done
fi

if [ "$DESCRIPTIONS" = 1 ]; then
  ARCHIVE=descriptions/gemma-4-31B-it.tar.gz
  hf download "$DESCQ_REPO" "$ARCHIVE" --local-dir ./precomputed_data
  tar -xzf "./precomputed_data/$ARCHIVE" -C ./precomputed_data/descriptions
  rm "./precomputed_data/$ARCHIVE"
fi

# Downloaded automatically on first use:
#   InstructBLIP Q-Former and EVA-CLIP ViT-g  (torch hub cache)
#   V-JEPA2 ViT-g and BGE-large               (./checkpoint/vjepa/)
#   Gemma-4-31B-it                            (Hugging Face cache, about 60 GB)
