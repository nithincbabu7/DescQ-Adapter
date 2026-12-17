import argparse
import os
from os.path import join
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from dataset.vqa_dataset import add_selection_args, feature_dirs, get_video_dir, load_unique_videos
from models.qwen3_vl_reranker import Qwen3VLReranker

# Step 2: Qwen3-VL-Reranker-2B embedding of every (prompt, video) pair
# python extract_reranker_embeddings.py --dataset T2VQA-DB --train_mode t0200_v0050 --splits 0


def get_args():
    parser = argparse.ArgumentParser('Precompute reranker embeddings')
    add_selection_args(parser)
    parser.add_argument('--model_path', default='./checkpoint/Qwen3-VL-Reranker-2B', type=str,
                        help='Local folder or Hugging Face id of Qwen3-VL-Reranker-2B')
    return parser.parse_args()


def rerank(model, video_path, prompt):
    """Returns (score, 2048-dim embedding) of one video and its prompt."""
    inputs = {
        "instruction": "Retrieve images or text relevant to the user's query.",
        "query": {"text": prompt.strip()},
        "documents": [{"video": os.path.abspath(video_path)}],
        "fps": 1.0,
        "max_frames": 64
    }
    with torch.no_grad():
        scores, embeddings = model.process(inputs)
    return scores[0], embeddings.squeeze(0).cpu().float().numpy()


def main(args):
    out_dir = feature_dirs(args.dataset)["alignment_features"]
    video_dir = get_video_dir(args.dataset)

    def out_path(v):
        return join(out_dir, v.replace('.mp4', ''), 'rerank_embeddings.npz')

    df = load_unique_videos(args.dataset, args.train_mode, args.splits)
    todo = df[[not os.path.exists(out_path(v)) for v in df['v']]]
    print(f"{args.dataset}: {len(df) - len(todo)} videos already done, {len(todo)} remaining")
    if len(todo) == 0:
        return

    model = Qwen3VLReranker(model_name_or_path=args.model_path)
    for _, row in tqdm(todo.iterrows(), total=len(todo)):
        score, features = rerank(model, join(video_dir, row['v']), row['prompt'])
        path = out_path(row['v'])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame({'scores': [score]}).to_csv(join(os.path.dirname(path), 'rerank_scores.csv'), index=False)
        np.savez(path, features=features)


if __name__=='__main__':
    main(get_args())
