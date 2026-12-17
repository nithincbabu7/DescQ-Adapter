# Shared settings of the training scripts
EXP_NAME="${EXP_NAME:-descq_adapter}"
MODULES="${MODULES:-gemma_desc_qformer reranker_head qualivision}"   # add prompt_qformer for the prompt-only ablation

feature_of() {  # --additional_features value of a module
  case $1 in
    gemma_desc_qformer) echo qwen3vl_description ;;
    reranker_head)      echo alignment ;;
    prompt_qformer)     echo video_qformer ;;
    *) echo "Unknown module: $1" >&2; return 1 ;;
  esac
}
