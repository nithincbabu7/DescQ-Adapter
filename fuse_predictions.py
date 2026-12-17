import argparse
import glob
import json
from os.path import join

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from utils.normalizer import Normalizer

# Final DescQ-Adapter score: min-max normalise each module's predictions, then average them.
# python fuse_predictions.py --dataset T2VQA-DB --train_mode t0200_v0050 --split 0


def get_args():
    parser = argparse.ArgumentParser('Combine the predictions of the three modules')
    parser.add_argument('--results_folder', default='./results/', type=str, help='Root folder of the results')
    parser.add_argument('--dataset', required=True, type=str, help='Dataset name: a folder in ./dataset/files/')
    parser.add_argument('--train_mode', default='t0200_v0050', type=str, help='Training mode of the predictions')
    parser.add_argument('--split', default=0, type=int, help='Split index')
    parser.add_argument('--exp_name', default='descq_adapter', type=str, help='Experiment name')
    parser.add_argument('--modules', default=['gemma_desc_qformer', 'reranker_head', 'qualivision'], nargs='+',
                        choices=['gemma_desc_qformer', 'reranker_head', 'qualivision', 'prompt_qformer'],
                        help='Modules to average. Use prompt_qformer instead of gemma_desc_qformer for the prompt-only ablation')
    return parser.parse_args()


def load_predictions(exp_dir, module):
    """Returns {video name: raw score} of one module."""
    if module == 'qualivision':
        # Single-video datasets give predictions_*.csv, pairwise ones scores_*.csv. The newest file is used.
        files = [f for kind in ('predictions', 'scores') for f in glob.glob(join(exp_dir, module, f'{kind}_VJEPA_*.csv'))]
        if not files:
            raise FileNotFoundError(f"No QualiVision predictions in {join(exp_dir, module)}")
        df = pd.read_csv(max(files, key=lambda f: f[-19:]))  # names end in <date>_<time>.csv
        return dict(zip(df['video_name'], df['Overall_MOS' if 'Overall_MOS' in df.columns else 'score']))
    df = pd.read_csv(join(exp_dir, module, 'test_results.csv'))
    if 'vid_name' in df.columns:
        return dict(zip(df['vid_name'], df['pred']))
    return {**dict(zip(df['v1'], df['pred1'])), **dict(zip(df['v2'], df['pred2']))}


def fuse(scores, params=None):
    """Averages normalised scores. `scores` maps module -> array; `params` holds saved min/max ranges."""
    normalizers = {m: Normalizer(params[m]) if params else Normalizer().fit(s) for m, s in scores.items()}
    normalized = {m: normalizers[m].transform(s) for m, s in scores.items()}
    return np.mean(list(normalized.values()), axis=0), normalized, {m: n.params for m, n in normalizers.items()}


def main(args):
    exp_dir = join(args.results_folder, args.dataset, args.train_mode, f'S_{args.split:02d}', args.exp_name)
    df_test = pd.read_csv(f'./dataset/files/{args.dataset}/test.csv')
    pairwise = 'v1' in df_test.columns
    videos = pd.unique(pd.concat([df_test['v1'], df_test['v2']]) if pairwise else df_test['v'])

    scores = {}
    for module in args.modules:
        predictions = load_predictions(exp_dir, module)
        missing = [v for v in videos if v not in predictions]
        if missing:
            raise ValueError(f"{module}: {len(missing)} test videos have no prediction, e.g. {missing[:3]}")
        scores[module] = np.array([predictions[v] for v in videos], dtype=float)
    combined, normalized, params = fuse(scores)
    final = dict(zip(videos, combined))

    if pairwise:
        out = df_test[['v1', 'v2', 'prompt', 'gt']].copy()
        out['pred1'], out['pred2'] = out['v1'].map(final), out['v2'].map(final)
        out['pred'] = np.where(out['pred1'] > out['pred2'], 0, 1)
        metric, value = 'pairwise_accuracy', float((out['pred'] == out['gt']).mean())
    else:
        gt_col = next(c for c in ('gt', 'gt_visual_quality', 'gt_quality') if c in df_test.columns)
        out = df_test[['v', 'prompt', gt_col]].rename(columns={'v': 'vid_name', gt_col: 'gt'})
        out['pred'] = out['vid_name'].map(final)
        for module in args.modules:
            out[f'pred_{module}'] = out['vid_name'].map(dict(zip(videos, normalized[module])))
        metric, value = 'SROCC', float(spearmanr(out['pred'], out['gt'])[0])

    suffix = '_prompt_only' if 'prompt_qformer' in args.modules else ''
    out.to_csv(join(exp_dir, f'combined_predictions{suffix}.csv'), index=False)
    with open(join(exp_dir, f'normalization{suffix}.json'), 'w') as f:
        json.dump(params, f, indent=2)  # used by inference.py
    print(f"{args.dataset} {' + '.join(args.modules)} | {metric}: {value:.4f} (n={len(out)})")


if __name__=='__main__':
    main(get_args())
