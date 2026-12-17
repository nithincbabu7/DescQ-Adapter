# DescQ-Adapter

Code for **Efficient Adaptation of AI-Generated Video Quality Assessment with Quality Descriptions** (TMLR, 12/2026).

DescQ-Adapter predicts the perceptual quality of AI-generated videos after finetuning on as few as 200 labels. It averages the normalised scores of three separately trained modules:

| Module | Name in the code | Input |
|---|---|---|
| Description Q-Former | `gemma_desc_qformer` | Video + quality and alignment descriptions written by Gemma-4-31B-it |
| Reranker head | `reranker_head` | Qwen3-VL-Reranker-2B embedding of the video and its prompt |
| QualiVision | `qualivision` | Video + prompt (V-JEPA2 + BGE-large) |

**Prompt-only version.** A lightweight alternative that needs no descriptions, so the 31B Gemma model is never run. The Q-Former (`prompt_qformer`) reads the text prompt instead, and the other two modules stay the same. Its performance is close to the full model: 0.687 against 0.693 on average over five datasets.

## 1. Environment setup

```bash
conda create -y -n descq_adapter -c conda-forge python=3.10
conda activate descq_adapter

pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e MA-LMM --no-deps
```

Or run `bash install.sh`, which does the same. Run all commands from the repository root.

The code was tested on one 48 GB GPU. Gemma-4-31B-it needs more memory: use a larger GPU, several GPUs, our precomputed descriptions, or the prompt-only version.

### Trained models

All files are on Hugging Face: [NithinC/DescQ-Adapter](https://huggingface.co/NithinC/DescQ-Adapter). Download only what you need:

```bash
bash checkpoint/download.sh T2VQA-DB               # one model
bash checkpoint/download.sh TaobaoVD-GC CRAVE-DB   # several models
bash checkpoint/download.sh all                    # all six models
bash checkpoint/download.sh descriptions           # precomputed Gemma descriptions
```

| Files | Name for `download.sh` | Size |
|---|---|---|
| Pretrained on TaobaoVD-GC | [`TaobaoVD-GC`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/TaobaoVD-GC) | 2.8 GB |
| Finetuned on T2VQA-DB | [`T2VQA-DB`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/T2VQA-DB) | 2.8 GB |
| Finetuned on CRAVE-DB | [`CRAVE-DB`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/CRAVE-DB) | 2.8 GB |
| Finetuned on VideoFeedback | [`VideoFeedback`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/VideoFeedback) | 2.8 GB |
| Finetuned on AIGVE-60K | [`AIGVE-60K`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/AIGVE-60K) | 2.8 GB |
| Finetuned on DynamicEval | [`DynamicEval_FA`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/DynamicEval_FA) | 2.8 GB |
| Precomputed Gemma descriptions | [`descriptions`](https://huggingface.co/NithinC/DescQ-Adapter/tree/main/descriptions) | 10 MB |

The finetuned models use 200 labels, split 0. Qwen3-VL-Reranker-2B is downloaded with the first model, and the other backbones on first use.

```
checkpoint/
  Qwen3-VL-Reranker-2B/
  TaobaoVD-GC/full/S_00/      # pretrained
  T2VQA-DB/t0200_v0050/S_00/  # finetuned; same for the other datasets
```

Each model folder supports both versions:

| Version | Files |
|---|---|
| Full model | `gemma_desc_qformer.pth`, `reranker_head.pth`, `qualivision.pt`, `normalization.json` |
| Prompt-only | `prompt_qformer.pth`, `reranker_head.pth`, `qualivision.pt`, `normalization_prompt_only.json` |

## 2. Inference

```bash
python inference.py \
  --video a.mp4 b.mp4 \
  --prompt "prompt of a" "prompt of b" \
  --checkpoint_dir checkpoint/T2VQA-DB/t0200_v0050/S_00 \
  --output scores.json
```

For many videos, pass a CSV file with `video` and `prompt` columns:

```bash
python inference.py --csv videos.csv --checkpoint_dir checkpoint/T2VQA-DB/t0200_v0050/S_00 --output scores.json
```

```
video,prompt
/data/videos/a.mp4,"a dog running on a beach, at sunset"
/data/videos/b.mp4,a red car in the rain
```

- **Prompt-only:** add `--prompt_only`. Gemma is not loaded, and about 10 GB of GPU memory is enough.
- **Batch size:** `--batch_size` (default 1) sets how many videos are processed together.

## 3. Data splits

The CSVs with prompts, labels and splits are in `dataset/files/`:

```
dataset/files/{dataset}/{train,val,test}.csv
dataset/files/{dataset}/label_{train_mode}/split_{00-09}/{train,val}.csv
```

`t0200_v0050` means 200 training and 50 validation labels. `t0100_v0050` and `t0500_v0100` are also included.

Download the videos of TaobaoVD-GC, T2VQA-DB, CRAVE-DB, VideoFeedback, AIGVE-60K and DynamicEval from their authors, then set each video folder in `dataset/files/dataset_directories.json`. The video names in the CSVs are relative to it.

## 4. Precompute features for training

```bash
# <dataset> <train_mode> <split>
bash scripts/precompute.sh TaobaoVD-GC full
bash scripts/precompute.sh T2VQA-DB t0200_v0050 0
```

This runs three steps, which you can also run one at a time:

| Step | Command | Output in `precomputed_data/` |
|---|---|---|
| ViT video features | `python qformer_video_features.py --dataset T2VQA-DB --train_mode t0200_v0050 --splits 0` | `vit_video_features_MB_80_20/` |
| Reranker embeddings | `python extract_reranker_embeddings.py --dataset T2VQA-DB --train_mode t0200_v0050 --splits 0` | `reranker2B_embeddings/` |
| Gemma descriptions | `python generate_descriptions.py --dataset T2VQA-DB --train_mode t0200_v0050 --splits 0` | `descriptions/gemma-4-31B-it/` |

- **Prompt-only:** the Gemma descriptions are not needed. Run only the first two steps.
- The test videos are always included, and videos that are already done are skipped.
- ViT features take about 30 MB per video.
- QualiVision reads the videos directly and needs no precomputation.

## 5. Pretrain on TaobaoVD-GC

```bash
bash scripts/pretrain.sh                                                        # full model
MODULES="prompt_qformer reranker_head qualivision" bash scripts/pretrain.sh     # prompt-only
```

`MODULES` selects what to train, for example `MODULES="reranker_head"`.

To finetune from your own pretrained models instead of ours, copy them from `results/TaobaoVD-GC/full/S_00/descq_adapter/` into one folder and set `PRETRAINED_DIR` to it:

| Trained file | Name in `PRETRAINED_DIR` |
|---|---|
| `gemma_desc_qformer/best_model.pth` | `gemma_desc_qformer.pth` |
| `prompt_qformer/best_model.pth` | `prompt_qformer.pth` |
| `reranker_head/best_model.pth` | `reranker_head.pth` |
| `qualivision/vjepa_best.pt` | `qualivision.pt` |

## 6. Finetune with few labels

This starts from the pretrained models in `checkpoint/TaobaoVD-GC/full/S_00/`.

```bash
bash scripts/finetune.sh                          # 200 labels, split 0, all five datasets
bash scripts/finetune.sh t0500_v0100 3            # 500 labels, split 3
DATASETS="CRAVE-DB" bash scripts/finetune.sh      # one dataset
```

The script trains each module, tests it and combines the predictions. For the prompt-only version, combine them with a second command:

```bash
DATASETS="CRAVE-DB" MODULES="prompt_qformer reranker_head qualivision" bash scripts/finetune.sh
python fuse_predictions.py --dataset CRAVE-DB --modules prompt_qformer reranker_head qualivision
```

Results are saved in:

```
results/{dataset}/{train_mode}/S_{split}/{exp_name}/
  gemma_desc_qformer/  reranker_head/  qualivision/     # checkpoint, logs and test predictions
  combined_predictions.csv                              # final scores
  normalization.json                                    # score ranges used by inference.py
```

The prompt-only version writes `prompt_qformer/`, `combined_predictions_prompt_only.csv` and `normalization_prompt_only.json`.

Pretraining keeps the checkpoint with the best validation score, and finetuning keeps the last one. QualiVision always keeps its best validation epoch.

## 7. Test the released models

Precompute the features of the test videos first (section 4).

```bash
bash scripts/evaluate.sh                          # all five datasets
DATASETS="CRAVE-DB" bash scripts/evaluate.sh      # one dataset
```

Prompt-only:

```bash
DATASETS="CRAVE-DB" MODULES="prompt_qformer reranker_head qualivision" bash scripts/evaluate.sh
python fuse_predictions.py --dataset CRAVE-DB --modules prompt_qformer reranker_head qualivision
```

Precomputed features and descriptions can differ slightly between machines and library versions. Individual scores may shift a little, but we do not expect a large effect on the overall performance.

## 8. Use a new dataset

1. Create `dataset/files/{name}/test.csv` and either `train.csv` and `val.csv` in the same folder (`--train_mode full`), or `label_t0200_v0050/split_00/{train,val}.csv`.
2. Add the video folder to `dataset/files/dataset_directories.json`.
3. Precompute, then finetune:

```bash
bash scripts/precompute.sh {name} t0200_v0050 0
DATASETS="{name}" bash scripts/finetune.sh t0200_v0050 0
```

CSV columns:

| Type | Columns | Label | Loss |
|---|---|---|---|
| Scores | `v, prompt, gt` | `gt` between 0 and 1, higher is better | MSE |
| Pairs | `v1, v2, prompt, gt` | `gt` is 1 if `v2` is better, 0 if `v1` is better | BCE on the score difference |

Videos must be `.mp4` files. The type is detected from the columns.

## Credits

- [MA-LMM](https://github.com/boheumd/MA-LMM) and [LAVIS](https://github.com/salesforce/LAVIS): `MA-LMM/` (MIT and BSD-3-Clause), with our changes to the Q-Former.
- [QualiVision](QualiVision/README.md): `QualiVision/` (MIT), extended to these datasets and to pairwise training.
- [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding): `models/qwen3_vl_reranker.py` (Apache-2.0), modified to also return the embedding.

## Citation

```bibtex
@article{babu2026_descq_adapter,
  title={Efficient Adaptation of {AI}-Generated Video Quality Assessment with Quality Descriptions},
  author={Nithin C. Babu and Aniruddha Mahapatra and Harsh Rangwani and Kuldeep Kulkarni and Rajiv Soundararajan},
  journal={Transactions on Machine Learning Research},
  issn={2835-8856},
  year={2026},
  url={https://openreview.net/forum?id=3o511CzhAC},
  note={}
}
```
