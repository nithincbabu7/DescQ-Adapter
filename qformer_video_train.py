import argparse
import os
from os.path import join
import json
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

import random
import math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F
from torch import nn

from dataset.vqa_dataset import T2VQADB, ai_vqa_collate_fn, feature_dirs, unroll_pairs
from models.combined_model import AIVidAssessor

# Results subfolder of each module
MODULE_FOLDERS = {
    'qwen3vl_description': 'gemma_desc_qformer',
    'alignment': 'reranker_head',
    'video_qformer': 'prompt_qformer',
}


def get_args():
    parser = argparse.ArgumentParser('Train one DescQ-Adapter module')

    parser.add_argument('--device', default='cuda', type=str, help='Device to load the models and data in (cuda/cuda:0/cpu)')
    parser.add_argument('--random_seed', default=0, type=int, help='Randomisation seed number for reproducing results')

    # Outputs go to <results_folder>/<train_dataset>/<train_mode>/S_<split>/<exp_name>/<module>/
    parser.add_argument('--results_folder', default='./results/', type=str, help='Root folder for checkpoints, predictions and logs')
    parser.add_argument('--exp_name', default='descq_adapter', type=str, help='Experiment name')
    parser.add_argument('--train_dataset', default='TaobaoVD-GC', type=str, help='Dataset name: a folder in ./dataset/files/')
    parser.add_argument('--train_mode', default='full', type=str,
                        help='full (all labels) or a limited-label mode such as t0200_v0050 (reads label_<train_mode>/split_<split>/)')
    parser.add_argument('--split', default=0, type=int, help='Split index for limited-label training')

    parser.add_argument('--additional_features', default=['qwen3vl_description'], type=str, nargs='+',
                        choices=list(MODULE_FOLDERS),
                        help='Module to train: qwen3vl_description (description Q-Former), alignment (reranker head) '
                             'or video_qformer (prompt-only ablation)')
    parser.add_argument('--pretrained_model_path', default='', type=str, help='Checkpoint to start from (for finetuning)')

    parser.add_argument('--lr', default=1e-4, type=float, help='Optimizer learning rate')
    parser.add_argument('--weight_decay', default=0.01, type=float, help='Optimizer weight decay')
    parser.add_argument('--lwca_warmup_iter', default=500, type=int, help='Linear warmup iterations before cosine annealing')
    parser.add_argument('--num_iterations', default=10000, type=int, help='Number of training iterations')
    parser.add_argument('--max_iter', default=0, type=int, help='Stop early at this iteration without changing the schedule (0: off)')
    parser.add_argument('--batch_size', default=16, type=int, help='Batch size')
    parser.add_argument('--gradient_accumulation_steps', default=1, type=int, help='Number of gradient accumulation steps per iteration')
    parser.add_argument('--iter_val_freq', default=500, type=int, help='Validate every N iterations')
    parser.add_argument('--select_from_iter', default=5000, type=int,
                        help='Full mode only: first iteration from which the best validation model is kept')

    parser.add_argument('--num_frames', default=80, type=int, help='Number of video frames used during feature extraction')
    parser.add_argument('--memory_bank_length', default=20, type=int, help='Memory bank length used during feature extraction')

    return parser.parse_args()


def build_input_data(samples, args, device, video_key='v'):
    v = samples[video_key]
    input_data = {"text_input": v['prompt']}
    if 'video' in v:
        input_data['image'] = v['video'].to(device)
    if 'alignment' in args.additional_features:
        input_data['alignment_feature'] = v['alignment_feats'].to(device)
    if 'qwen3vl_description' in args.additional_features:
        input_data['qwen3vl_quality_description'] = v['qwen3vl_quality_description']
        input_data['qwen3vl_alignment_description'] = v['qwen3vl_alignment_description']
    return input_data


def save_trainable(model, path):
    """Saves trained weights only. Load with strict=False on top of the pretrained backbone."""
    trained_param_names = {name for name, param in model.named_parameters() if param.requires_grad}
    torch.save({k: v for k, v in model.state_dict().items() if k in trained_param_names}, path)


def load_trainable(model, path, device):
    """Loads trained weights and stops if the file does not match the model."""
    state_dict = torch.load(path, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    missing = [k for k in missing if k in trainable]
    if missing or unexpected:
        raise RuntimeError(f"{path} does not match this model. Missing: {missing[:5]}, unexpected: {unexpected[:5]}")


def build_eval_loader(df, args, dataset):
    """Returns a loader over unique videos, and the original pairs for pairwise datasets."""
    pair_df = df if 'v1' in df.columns else None
    data = T2VQADB(feature_dirs(dataset, args.num_frames, args.memory_bank_length),
                   unroll_pairs(df) if pair_df is not None else df, args.additional_features)
    return DataLoader(data, batch_size=args.batch_size, shuffle=False, collate_fn=ai_vqa_collate_fn), pair_df


def main(args):
    torch.manual_seed(args.random_seed)
    random.seed(args.random_seed)
    np.random.seed(args.random_seed)

    model_loc = join(args.results_folder, args.train_dataset, args.train_mode, f'S_{args.split:02d}', args.exp_name,
                     '_'.join(MODULE_FOLDERS[f] for f in args.additional_features))
    os.makedirs(model_loc, exist_ok=True)
    writer = SummaryWriter(log_dir=join(model_loc, 'runs'))
    with open(join(model_loc, 'config_training.txt'), 'w') as f:
        json.dump(args.__dict__, f, indent=2)

    print(f"\nExperiment Name: {args.exp_name} | Train Dataset: {args.train_dataset}\n")

    model = AIVidAssessor(
        args.device,
        additional_features=args.additional_features,
        is_eval=False,
        num_frames=args.num_frames,
        memory_bank_length=args.memory_bank_length,
    )

    if args.pretrained_model_path:
        print(f"Loading pretrained checkpoint from {args.pretrained_model_path}...")
        load_trainable(model, args.pretrained_model_path, args.device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} parameters")

    model = model.to(args.device)
    model.train()

    files_dir = f'./dataset/files/{args.train_dataset}'
    split_dir = files_dir if args.train_mode == 'full' else f'{files_dir}/label_{args.train_mode}/split_{args.split:02d}'
    df_train = pd.read_csv(f'{split_dir}/train.csv')
    df_val = pd.read_csv(f'{split_dir}/val.csv')
    df_test = pd.read_csv(f'{files_dir}/test.csv')

    train_data = T2VQADB(feature_dirs(args.train_dataset, args.num_frames, args.memory_bank_length),
                         df_train, args.additional_features)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=ai_vqa_collate_fn)
    train_iter_loader = iter(train_loader)
    val_loader, df_val_pair = build_eval_loader(df_val, args, args.train_dataset)

    optimizer = torch.optim.AdamW([{'params': model.parameters()}], lr=args.lr, weight_decay=args.weight_decay)
    lr_lambda = (
        lambda cur_iter: cur_iter / args.lwca_warmup_iter
        if cur_iter <= args.lwca_warmup_iter
        else 0.5 * (1 + math.cos(math.pi * (cur_iter - args.lwca_warmup_iter) / (args.num_iterations - args.lwca_warmup_iter)))
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # MSE on the score for single-video datasets, BCE on the score difference for pairwise datasets
    mse_loss = nn.MSELoss()
    bce_loss = nn.BCEWithLogitsLoss()

    best_perf = -np.inf
    final_model_path = None

    for iterations in tqdm(range(1, args.num_iterations+1)):

        optimizer.zero_grad()
        log_loss = []

        for _ in range(args.gradient_accumulation_steps):

            try:
                samples = next(train_iter_loader)
            except StopIteration:
                train_iter_loader = iter(train_loader)
                samples = next(train_iter_loader)

            gt = samples['gt'].to(args.device)
            if train_data.dataset_type == 'single':
                y_pred = model(build_input_data(samples, args, args.device, video_key='v'))['quality_prediction']
                loss = mse_loss(F.sigmoid(y_pred).view(-1), gt.view(-1))
            else:
                y_pred_1 = model(build_input_data(samples, args, args.device, video_key='v1'))['quality_prediction']
                y_pred_2 = model(build_input_data(samples, args, args.device, video_key='v2'))['quality_prediction']
                loss = bce_loss((y_pred_2 - y_pred_1).view(-1), gt.view(-1))

            log_loss.append(loss.item())
            (loss / args.gradient_accumulation_steps).backward()

        writer.add_scalar('loss', np.mean(log_loss), iterations)
        optimizer.step()
        writer.add_scalar('extra_info/LR', optimizer.param_groups[0]['lr'], iterations)
        scheduler.step()

        if iterations % args.iter_val_freq == 0:
            model.eval()
            perf, df_pred = test_model(model, val_loader, args, device=args.device, pair_df=df_val_pair)
            df_pred.to_csv(join(model_loc, 'val_results_iter_%06d.csv' % iterations), index=False)
            writer.add_scalar('val/perf', perf, iterations)
            # Pretraining keeps the best validation model from `select_from_iter` onwards
            if args.train_mode == 'full' and iterations >= args.select_from_iter and perf > best_perf:
                best_perf = perf
                final_model_path = join(model_loc, 'best_model.pth')
                save_trainable(model, final_model_path)
                print('Best model obtained at iteration: %d' % iterations)
            model.train()

        if args.max_iter and iterations >= args.max_iter:
            break

    # Limited-label finetuning always uses the last iteration. So does a full run too short for best-model selection.
    if final_model_path is None:
        final_model_path = join(model_loc, 'last_model.pth')
        save_trainable(model, final_model_path)
        print('Saved the last model, iteration: %d' % iterations)

    print(f"Testing {final_model_path}...")
    load_trainable(model, final_model_path, args.device)
    model.eval()
    test_loader, df_test_pair = build_eval_loader(df_test, args, args.train_dataset)
    perf, df_pred = test_model(model, test_loader, args, device=args.device, pair_df=df_test_pair)
    df_pred.to_csv(join(model_loc, 'test_results.csv'), index=False)
    if perf is not None:  # test.csv may have no 'gt' column
        writer.add_scalar('test/perf', perf, iterations)
        print(f"Test {'pairwise accuracy' if df_test_pair is not None else 'SROCC'}: {perf:.4f}")
    writer.close()


def test_model(model, loader, args, device, pair_df=None):
    """Returns (score, predictions): SROCC for single videos, accuracy for pairs, None without labels."""
    with torch.no_grad():
        df_val = pd.DataFrame()
        for samples in tqdm(loader):
            y_pred = model(build_input_data(samples, args, device, video_key='v'))['quality_prediction']
            pred_data = {
                "vid_name": samples['v']['vid_name'],
                "pred": F.sigmoid(y_pred).view(-1).cpu().numpy(),
            }
            if 'gt' in samples:
                pred_data["gt"] = samples['gt'].view(-1).cpu().numpy()
            df_val = pd.concat((df_val, pd.DataFrame(pred_data)), ignore_index=True)

    if pair_df is not None:
        pred_map = dict(zip(df_val['vid_name'], df_val['pred']))
        merged = pair_df.copy()
        merged['pred1'] = merged['v1'].map(pred_map)
        merged['pred2'] = merged['v2'].map(pred_map)
        merged['pred'] = (merged['pred2'] >= merged['pred1']).astype(float)  # ties count as "v2 preferred"
        score = float((merged['pred'] == merged['gt']).mean()) if 'gt' in merged.columns else None
        return score, merged

    if 'gt' not in df_val.columns:
        return None, df_val
    score, _ = spearmanr(df_val['pred'], df_val['gt'])
    return score, df_val


if __name__=='__main__':
    args = get_args()
    main(args)
