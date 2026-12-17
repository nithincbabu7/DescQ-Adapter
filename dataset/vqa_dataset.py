from os.path import join
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate
import json
import numpy as np
import torch

import pandas as pd
from decord import VideoReader, cpu

FILES_DIR = './dataset/files'
PRECOMPUTED_DIR = './precomputed_data'


def get_video_dir(dataset):
    """Folder that the video paths in the dataset CSVs are relative to."""
    with open(join(FILES_DIR, 'dataset_directories.json')) as f:
        return json.load(f)[dataset]


def load_unique_videos(dataset, train_mode='full', splits=(0,)):
    """Unique videos (v, prompt) of test.csv and the train/val CSVs of the given mode and splits."""
    folders = [''] if train_mode == 'full' else [f'label_{train_mode}/split_{s:02d}' for s in splits]
    csvs = [join(FILES_DIR, dataset, 'test.csv')]
    csvs += [join(FILES_DIR, dataset, folder, f'{part}.csv') for folder in folders for part in ('train', 'val')]
    df = pd.concat([unroll_pairs(pd.read_csv(f))[['v', 'prompt']] for f in csvs], ignore_index=True)
    df['prompt'] = df['prompt'].fillna('')
    return unroll_pairs(df)


def add_selection_args(parser):
    """Arguments shared by the precomputation scripts: which videos to process."""
    parser.add_argument('--dataset', required=True, type=str, help='Dataset name: a folder in ./dataset/files/')
    parser.add_argument('--train_mode', default='full', type=str,
                        help='full or a limited-label mode such as t0200_v0050. test.csv is always included')
    parser.add_argument('--splits', default=[0], type=int, nargs='+', help='Splits to process in limited-label modes')


def feature_dirs(dataset, num_frames=80, memory_bank_length=20):
    """Folders holding the precomputed inputs of one dataset."""
    return {
        "video_qformer_features": join(PRECOMPUTED_DIR, f'vit_video_features_MB_{num_frames}_{memory_bank_length}', dataset),
        "alignment_features": join(PRECOMPUTED_DIR, 'reranker2B_embeddings', dataset),
        "gemma_descriptions": join(PRECOMPUTED_DIR, 'descriptions', 'gemma-4-31B-it', dataset),
    }


def unroll_pairs(df):
    """One row per unique video: pairwise CSVs (v1, v2) become single-video ones (v)."""
    if 'v1' in df.columns:
        d1 = df[['v1', 'prompt']].rename(columns={'v1': 'v'})
        d2 = df[['v2', 'prompt']].rename(columns={'v2': 'v'})
        df = pd.concat([d1, d2], ignore_index=True)
    return df.drop_duplicates('v').reset_index(drop=True)


def ai_vqa_collate_fn(batch):
    collated_batch = {}
    for key in batch[0].keys():
        values = [sample[key] for sample in batch]
        if isinstance(values[0], dict):
            collated_batch[key] = ai_vqa_collate_fn(values)
        else:
            collated_batch[key] = default_collate(values)
    return collated_batch


class T2VQADB(Dataset):
    """CSV columns: `v, prompt, gt` (one score per video) or `v1, v2, prompt, gt` (pairs, gt=1 if v2 is better)."""

    def __init__(
            self, input_dir, df_data, additional_features,
            transform=None, num_frames=80, input_format='precomputed_video_features',
        ):
        self.input_dir = input_dir
        if 'v1' in df_data.columns and 'v2' in df_data.columns:
            self.dataset_type = 'pair'
        elif 'v' in df_data.columns:
            self.dataset_type = 'single'
        else:
            raise ValueError("df_data must contain either 'v' or ('v1' and 'v2') columns")
        # VideoFeedback/AIGVE-60K have no single `gt` column; derive it from the
        # dataset's primary quality column.
        if self.dataset_type == 'single' and 'gt' not in df_data.columns:
            for cand in ('gt_visual_quality', 'gt_quality'):
                if cand in df_data.columns:
                    df_data = df_data.copy()
                    df_data['gt'] = df_data[cand]
                    break
        # Some CSVs (e.g. VideoFeedback) have blank prompt cells, which pandas reads as NaN.
        if 'prompt' in df_data.columns and df_data['prompt'].isna().any():
            df_data = df_data.copy()
            df_data['prompt'] = df_data['prompt'].fillna('')
        self.df_data = df_data
        self.transform = transform
        self.num_frames = num_frames
        self.input_format = input_format
        self.additional_features = additional_features

    def __len__(self):
        return len(self.df_data)

    def single_sample_load(self, idx, column_name='v'):
        row = self.df_data.iloc[idx]
        vid_rel = row[column_name]
        vid_stem = vid_rel.replace('.mp4', '')
        sub = {"vid_name": vid_rel, "prompt": row['prompt']}

        if 'video_qformer' in self.additional_features or 'qwen3vl_description' in self.additional_features:
            if self.input_format == 'raw_video':
                vr = VideoReader(join(self.input_dir["input_videos"], vid_rel), ctx=cpu(0))
                n = len(vr)
                n_sampled = np.round(np.linspace(0, n-1, self.num_frames)).astype(int)
                frames = vr.get_batch(n_sampled).permute(3, 0, 1, 2).float()
                sub["video"] = self.transform(frames)
            elif self.input_format == 'precomputed_video_features':
                sub["video"] = np.load(join(self.input_dir["video_qformer_features"], vid_stem + '.npz'))['vit_video_features']

        if 'alignment' in self.additional_features:
            sub['alignment_feats'] = np.load(join(
                self.input_dir["alignment_features"], vid_stem, 'rerank_embeddings.npz'))['features']

        if 'qwen3vl_description' in self.additional_features:
            # Gemma stores prompt2/prompt3 as chat dicts; extract the caption string.
            with open(join(self.input_dir["gemma_descriptions"], vid_stem, "gemma-4-31B_generations.json"), 'r') as f:
                gen_data = json.load(f)
            sub['qwen3vl_quality_description'] = gen_data['prompt2']['content']
            sub['qwen3vl_alignment_description'] = gen_data['prompt3']['content']

        return sub

    def __getitem__(self, idx):
        return_data = {}
        if self.dataset_type == 'single':
            return_data['v'] = self.single_sample_load(idx, column_name='v')
        else:
            return_data['v1'] = self.single_sample_load(idx, column_name='v1')
            return_data['v2'] = self.single_sample_load(idx, column_name='v2')

        if 'gt' in self.df_data.columns:
            return_data['gt'] = torch.tensor(self.df_data.iloc[idx]['gt'], dtype=torch.float32)

        return return_data
