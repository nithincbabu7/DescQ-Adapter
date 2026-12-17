import argparse
import os
from os.path import join
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import models.transformers_compat  # noqa: F401  (must come before lavis)
from lavis.models import load_model_and_preprocess

from dataset.vqa_dataset import T2VQADB, add_selection_args, feature_dirs, get_video_dir, load_unique_videos

# Step 1: memory-bank-compressed ViT features of every video
# python qformer_video_features.py --dataset T2VQA-DB --train_mode t0200_v0050 --splits 0


def get_args():
    parser = argparse.ArgumentParser('Precompute ViT video features')
    add_selection_args(parser)
    parser.add_argument('--batch_size', default=1, type=int, help='Batch size')
    parser.add_argument('--device', default='cuda', type=str, help='Device to be used (cuda/cpu)')
    parser.add_argument('--num_frames', default=80, type=int, help='Number of uniformly sampled frames')
    parser.add_argument('--memory_bank_length', default=20, type=int, help='Memory bank length')
    return parser.parse_args()


def load_vit(device='cuda', num_frames=80, memory_bank_length=20):
    model, vis_processors, _ = load_model_and_preprocess(
        name="blip2_vicuna_instruct_malmm",
        model_type="vicuna7b",
        is_eval=True,
        device=device,
        memory_bank_length=memory_bank_length,
        num_frames=num_frames,
    )
    return model.to(device).eval(), vis_processors['eval']


def extract_features(model, transform, df, video_dir, device='cuda', num_frames=80, batch_size=1):
    """Yields (video name, features) for each row of df."""
    data = T2VQADB({"input_videos": video_dir}, df, ['video_qformer'],
                   transform=transform, num_frames=num_frames, input_format='raw_video')
    loader = DataLoader(data, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for samples in tqdm(loader):
            features = model.forward_vit_video_features({"image": samples['v']['video'].to(device)})
            for name, feature in zip(samples['v']['vid_name'], features):
                yield name, feature.cpu().numpy()


def main(args):
    out_dir = feature_dirs(args.dataset, args.num_frames, args.memory_bank_length)["video_qformer_features"]

    def out_path(v):
        return join(out_dir, v.replace('.mp4', '') + '.npz')

    df = load_unique_videos(args.dataset, args.train_mode, args.splits)
    todo = df[[not os.path.exists(out_path(v)) for v in df['v']]].reset_index(drop=True)
    print(f"{args.dataset}: {len(df) - len(todo)} videos already done, {len(todo)} remaining")
    if len(todo) == 0:
        return

    model, transform = load_vit(args.device, args.num_frames, args.memory_bank_length)
    for name, feature in extract_features(model, transform, todo, get_video_dir(args.dataset),
                                          args.device, args.num_frames, args.batch_size):
        os.makedirs(os.path.dirname(out_path(name)), exist_ok=True)
        np.savez_compressed(out_path(name), vit_video_features=feature)


if __name__=='__main__':
    main(get_args())
