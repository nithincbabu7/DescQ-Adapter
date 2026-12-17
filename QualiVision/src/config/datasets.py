"""
Dataset registry for custom AI-video quality-assessment datasets.

This module is the single source of truth that maps a dataset *name* (as used on
the command line, e.g. ``--dataset T2VQA-DB``) onto:

  * the on-disk video base directory (read from ``data/dataset_directories.json``),
  * the CSV column schema (which column holds the video path / prompt / quality target),
  * how the raw target should be rescaled onto the model's 1-5 MOS range, and
  * the train/val/test CSV paths and the results output directory.

The custom CSVs do NOT follow the README's TaobaoVD layout; they live flat under
``data/{dataset}/...`` and reference videos by a path relative to the dataset's
video base dir. See the accompanying plan / CLAUDE.md for the rationale.
"""

import json
from pathlib import Path
from typing import Dict, Any

# PROJECT_ROOT is two levels above this file (src/config/datasets.py -> repo root),
# matching src/config/config.py.
PROJECT_ROOT = Path(__file__).parent.parent.parent
# Dataset CSVs and results are shared with the rest of DescQ-Adapter.
RELEASE_ROOT = PROJECT_ROOT.parent
DATA_DIR = RELEASE_ROOT / "dataset" / "files"
RESULTS_DIR = RELEASE_ROOT / "results"
DEFAULT_EXP_NAME = "descq_adapter"
DATASET_DIRECTORIES_JSON = DATA_DIR / "dataset_directories.json"
PRECOMPUTED_DIRECTORIES_JSON = PROJECT_ROOT / "precomputed_directories.json"

# Per-dataset schema. ``target_scale``/``target_offset`` map the raw label onto the
# model's 1-5 range via ``raw * scale + offset`` (unit 0-1 targets -> 1-5 with 4/1).
# ``pairwise`` datasets have no per-video MOS and use a dedicated eval-only path.
DATASET_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "TaobaoVD-GC": dict(
        # Original VQualA challenge set. The full set lives flat at
        # data/TaobaoVD-GC/{train,val,test}.csv (select with --flat); small-sample
        # subsets live at data/TaobaoVD-GC/{label}/{split}/{train,val}.csv (select with
        # --label/--split). Both share data/TaobaoVD-GC/test.csv.
        # Overall_MOS is already in 1-5 units (it equals gt*4+1), so no rescale; the
        # existing single-target + broadcast path repeats it across the 5 head dims so
        # the Overall (last) dim drives metrics, matching predictions[:, -1].
        video_col="v", prompt_col="prompt", target_col="Overall_MOS",
        target_scale=1.0, target_offset=0.0, pairwise=False,
    ),
    "AIGVE-60K": dict(
        video_col="v", prompt_col="prompt", target_col="gt_quality",
        target_scale=4.0, target_offset=1.0, pairwise=False,
    ),
    "CRAVE-DB": dict(
        video_col="v", prompt_col="prompt", target_col="MOS",
        target_scale=4.0, target_offset=1.0, pairwise=False,
    ),
    "T2VQA-DB": dict(
        video_col="v", prompt_col="prompt", target_col="MOS",
        target_scale=4.0, target_offset=1.0, pairwise=False,
    ),
    "VideoFeedback": dict(
        video_col="v", prompt_col="prompt", target_col="gt_visual_quality",
        target_scale=4.0, target_offset=1.0, pairwise=False,
    ),
    "DynamicEval": dict(
        # Pairwise preference dataset: v1/v2 are the two videos, gt is the winner
        # (gt=1 -> v2 preferred). Eval-only; no single per-video target column.
        video_col="v1", prompt_col="prompt", target_col=None,
        v1_col="v1", v2_col="v2", gt_col="gt",
        target_scale=4.0, target_offset=1.0, pairwise=True,
    ),
    "DynamicEval_FA": dict(
        # Pairwise preference dataset: v1/v2 are the two videos, gt is the winner
        # (gt=1 -> v2 preferred). Eval-only; no single per-video target column.
        video_col="v1", prompt_col="prompt", target_col=None,
        v1_col="v1", v2_col="v2", gt_col="gt",
        target_scale=4.0, target_offset=1.0, pairwise=True,
    ),
}

DEFAULT_LABEL = "label_t0200_v0050"
DEFAULT_SPLIT = "split_00"


def _load_directories() -> Dict[str, str]:
    """Video folders; relative paths are resolved from the DescQ-Adapter folder."""
    with open(DATASET_DIRECTORIES_JSON) as f:
        return {name: str(RELEASE_ROOT / path) for name, path in json.load(f).items()}


def _default_schema(name: str) -> Dict[str, Any]:
    """Schema of a dataset without an entry above: columns v/prompt/gt, or v1/v2/prompt/gt for pairs."""
    with open(DATA_DIR / name / "test.csv") as f:
        columns = f.readline().strip().split(",")
    if "v1" in columns:
        return DATASET_SCHEMAS["DynamicEval_FA"]
    return dict(video_col="v", prompt_col="prompt", target_col="gt",
                target_scale=4.0, target_offset=1.0, pairwise=False)


def gemma_path_template() -> str:
    """
    Return the on-disk path template for the Gemma-generated descriptions, read from
    ``data/precomputed_directories.json`` (key ``gemma_descriptions``). The template
    contains ``{dataset}`` and ``{vid_name}`` placeholders, e.g.
    ``.../gemma_descriptions/{dataset}/{vid_name}/gemma-4-31B_generations.json``.
    """
    with open(PRECOMPUTED_DIRECTORIES_JSON) as f:
        return str(RELEASE_ROOT / json.load(f)["gemma_descriptions"])


def list_datasets() -> list:
    """Return the dataset names known to the registry."""
    return list(DATASET_SCHEMAS.keys())


def get_dataset_spec(name: str) -> Dict[str, Any]:
    """
    Return the schema for ``name`` augmented with its resolved ``video_base``.

    Raises KeyError if the dataset is missing from ``data/dataset_directories.json``.
    """
    dirs = _load_directories()
    if name not in dirs:
        raise KeyError(
            f"Dataset '{name}' not found in {DATASET_DIRECTORIES_JSON}"
        )
    spec = dict(DATASET_SCHEMAS.get(name) or _default_schema(name))
    spec["name"] = name
    spec["video_base"] = dirs[name]
    return spec


def dataset_kwargs_from_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build the kwargs forwarded to ``TaobaoVDDataset`` for a non-pairwise dataset:
    column names, single-target column, rescaling and broadcast.
    """
    return dict(
        video_col=spec["video_col"],
        prompt_col=spec["prompt_col"],
        target_cols=[spec["target_col"]] if spec.get("target_col") else None,
        target_scale=spec.get("target_scale", 1.0),
        target_offset=spec.get("target_offset", 0.0),
        broadcast_target=bool(spec.get("target_col")),
    )


def pairwise_dataset_kwargs_from_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build the kwargs forwarded to ``TaobaoVDDataset`` for a *pairwise* dataset
    (e.g. DynamicEval): each row holds two videos (``v1_col``/``v2_col``), a shared
    prompt, and a binary preference label ``gt_col`` (0 -> v1 better, 1 -> v2 better).
    No target rescale/broadcast -- ``gt`` is a raw 0/1 label, not a MOS.
    """
    return dict(
        pairwise=True,
        v1_col=spec["v1_col"],
        v2_col=spec["v2_col"],
        gt_col=spec["gt_col"],
        prompt_col=spec["prompt_col"],
    )


def get_split_paths(name: str,
                    label: str = DEFAULT_LABEL,
                    split: str = DEFAULT_SPLIT,
                    flat: bool = False) -> Dict[str, Any]:
    """
    Resolve all paths needed to train/evaluate on a dataset split.

    ``flat=True`` forces the flat data/{name}/{train,val,test}.csv layout for any
    dataset (ignoring ``label``/``split``), even if its schema isn't marked flat.

    Returns a dict with:
      train_csv, val_csv, test_csv : absolute CSV paths
      video_base                   : video root dir for relative ``v`` paths
      results_dir                  : results/{name}/{mode}/S_{split}/{exp_name}/qualivision
      spec                         : the full dataset spec (schema + video_base)
    """
    spec = get_dataset_spec(name)
    if flat or spec.get("flat"):
        # Flat datasets keep train/val/test.csv directly under data/{name}/ (no
        # label/split subdirs); those args are ignored and results live at results/{name}/full/.
        base = DATA_DIR / name
        return {
            "train_csv": str(base / "train.csv"),
            "val_csv": str(base / "val.csv"),
            "test_csv": str(base / "test.csv"),
            "video_base": spec["video_base"],
            "results_dir": str(RESULTS_DIR / name / "full" / "S_00" / DEFAULT_EXP_NAME / "qualivision"),
            "spec": spec,
        }
    split_dir = DATA_DIR / name / label / split
    return {
        "train_csv": str(split_dir / "train.csv"),
        "val_csv": str(split_dir / "val.csv"),
        "test_csv": str(DATA_DIR / name / "test.csv"),
        "video_base": spec["video_base"],
        "results_dir": str(RESULTS_DIR / name / label.replace("label_", "") / split.replace("split_", "S_")
                           / DEFAULT_EXP_NAME / "qualivision"),
        "spec": spec,
    }
