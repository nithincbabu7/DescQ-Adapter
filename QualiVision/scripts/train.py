#!/usr/bin/env python3
"""
QualiVision Model Training Script

This script provides training capabilities for both DOVER++ and V-JEPA2 models.
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

import torch
import wandb
from torch.cuda.amp import GradScaler

# Run W&B locally by default (writes to ./wandb/, no account/login required).
# Override with WANDB_MODE=online for cloud sync, or WANDB_MODE=disabled to skip.
os.environ.setdefault("WANDB_MODE", "offline")

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.dover_model import DOVERModel
from src.models.vjepa_model import VJEPAModel
from src.utils.dataset import create_data_loaders
from src.utils.training import HybridLossFunction, train_epoch, evaluate, create_optimizer
from src.utils.metrics import compute_vquala_score, compute_pairwise_accuracy
from src.utils.memory import ultra_memory_cleanup
from src.utils.checkpoint import load_checkpoint, trained_state_dict
from src.config.config import *
from src.config.datasets import (
    get_split_paths,
    dataset_kwargs_from_spec,
    pairwise_dataset_kwargs_from_spec,
    gemma_path_template,
    DEFAULT_LABEL,
    DEFAULT_SPLIT,
)


def create_model(model_type: str, device: str = 'cuda'):
    """Create model based on type."""
    if model_type == 'dover':
        config = DOVER_CONFIG
        model = DOVERModel(
            dover_weights_path=str(MODELS_DIR / "DOVER_plus_plus.pth"),
            text_encoder_name=config["text_encoder"],
            device=device
        )
    elif model_type == 'vjepa':
        config = VJEPA_CONFIG
        model = VJEPAModel(
            vjepa_model_id=config["video_encoder"],
            text_model_id=config["text_encoder"],
            freeze_ratio=config["freeze_ratio"],
            device=device
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return model, config


def main():
    parser = argparse.ArgumentParser(description="Train QualiVision models")
    parser.add_argument('--model', choices=['dover', 'vjepa'], required=True)
    parser.add_argument('--dataset', type=str, default=None,
                        help='Registry dataset name (e.g. T2VQA-DB). Resolves CSVs + '
                             'video dir + schema from data/dataset_directories.json.')
    parser.add_argument('--label', type=str, default=DEFAULT_LABEL,
                        help=f'Label variant folder (default: {DEFAULT_LABEL})')
    parser.add_argument('--split', type=str, default=DEFAULT_SPLIT,
                        help=f'Split folder (default: {DEFAULT_SPLIT})')
    parser.add_argument('--flat', action='store_true',
                        help='Use flat data/{dataset}/{train,val,test}.csv, ignoring '
                             '--label/--split')
    parser.add_argument('--data', type=str, default=None,
                        help='Legacy: path to data dir with train/val/labels layout '
                             '(used only when --dataset is omitted)')
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--wandb', action='store_true', help='Use W&B logging')
    parser.add_argument('--text_input',
                        choices=['prompt', 'gemma_quality_description', 'gemma_alignment_description'],
                        default='prompt',
                        help="Text fed to the text encoder: the generation prompt "
                             "(default) or a per-video Gemma quality/alignment description.")

    args = parser.parse_args()

    if not args.dataset and not args.data:
        parser.error("Provide either --dataset <name> or --data <path>")

    if args.text_input != 'prompt' and not args.dataset:
        parser.error("--text_input gemma_* requires --dataset (gemma descriptions are "
                     "keyed by dataset name + registry video paths)")

    # Create model and get config
    model, config = create_model(args.model)

    # Optional transfer-learning init: load model weights from a prior checkpoint
    # (e.g. the TaobaoVD-GC pre-trained model). Weights only -- optimizer/scheduler and
    # best-score tracking start fresh for this dataset / LR schedule.
    if args.resume:
        if not os.path.exists(args.resume):
            parser.error(f"--resume checkpoint not found: {args.resume}")
        print(f"Resuming model weights from: {args.resume}")
        load_checkpoint(model, args.resume)
        print("✓ Loaded checkpoint weights")

    # Override config with command line args
    if args.batch_size:
        config["batch_size"] = args.batch_size
    if args.lr:
        config["learning_rate"] = args.lr

    print(f"Training {args.model.upper()} model")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Learning rate: {config['learning_rate']}")

    # For V-JEPA2 the dataset must run frames through the model's video processor and
    # encode prompts with its text encoder (otherwise forward() fails); DOVER takes the
    # manual frame path + raw prompt strings.
    if args.model == 'vjepa':
        video_processor = model.vproc
        text_encoder = model.tenc
    else:
        video_processor = None
        text_encoder = None

    # Resolve data paths + per-dataset schema
    is_pairwise = False
    if args.dataset:
        paths = get_split_paths(args.dataset, args.label, args.split, flat=args.flat)
        spec = paths["spec"]
        # Pairwise datasets (e.g. DynamicEval) train on video pairs with a BCE objective;
        # detected here from the registry spec (no CLI flag) and threaded through the
        # dataset (two videos + gt) and the loss (see pairwise_bce_loss).
        is_pairwise = bool(spec.get("pairwise"))
        train_csv, val_csv = paths["train_csv"], paths["val_csv"]
        train_video_dir = val_video_dir = paths["video_base"]
        dataset_kwargs = (pairwise_dataset_kwargs_from_spec(spec) if is_pairwise
                          else dataset_kwargs_from_spec(spec))
        output_dir = args.output or paths["results_dir"]
    else:
        train_csv = str(Path(args.data) / "train" / "labels" / "train_labels.csv")
        val_csv = str(Path(args.data) / "val" / "labels" / "val_labels.csv")
        train_video_dir = str(Path(args.data) / "train" / "videos")
        val_video_dir = str(Path(args.data) / "val" / "videos")
        dataset_kwargs = None
        output_dir = args.output or 'models'

    # Swap the text encoder's input over to the per-video Gemma descriptions if requested.
    if args.text_input != 'prompt':
        dataset_kwargs = dict(dataset_kwargs or {})
        dataset_kwargs.update(
            text_input=args.text_input,
            gemma_path_template=gemma_path_template(),
            dataset_name=args.dataset,
        )

    train_loader, val_loader = create_data_loaders(
        train_csv=train_csv,
        val_csv=val_csv,
        train_video_dir=train_video_dir,
        val_video_dir=val_video_dir,
        batch_size=config["batch_size"],
        num_frames=config["num_frames"],
        resolution=config["video_resolution"][0],
        video_processor=video_processor,
        text_encoder=text_encoder,
        dataset_kwargs=dataset_kwargs,
    )

    # Training setup
    loss_fn = HybridLossFunction()
    optimizer = create_optimizer(
        model,
        learning_rate=config["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        discriminative_lr=config.get("discriminative_lr"),
    )
    accumulation_steps = config.get("gradient_accumulation_steps", 8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = GradScaler()
    
    # Initialize W&B if requested
    if args.wandb:
        wandb.init(project="QualiVision", config=config)
    
    best_score = 0.0
    
    # Training loop
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_metrics = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            loss_fn=loss_fn,
            accumulation_steps=accumulation_steps,
            epoch=epoch
        )
        
        # Validate
        val_metrics, predictions, targets = evaluate(
            model=model,
            val_loader=val_loader,
            loss_fn=loss_fn
        )
        
        # Selection metric: pairwise preference accuracy for pairwise datasets,
        # else the VQualA score (SROCC+PLCC)/2 on Overall. Both are higher-is-better.
        if is_pairwise:
            score = compute_pairwise_accuracy(predictions, targets)
            score_name = "Pairwise Acc"
        else:
            score = compute_vquala_score(predictions, targets)
            score_name = "VQualA Score"

        print(f"Epoch {epoch+1} Results:")
        print(f"  Train Loss: {train_metrics['train_loss']:.4f}")
        print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
        print(f"  {score_name}: {score:.4f}")

        # Save best model
        if score > best_score:
            best_score = score
            os.makedirs(output_dir, exist_ok=True)
            ckpt_path = os.path.join(output_dir, f"{args.model}_best.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': trained_state_dict(model) if args.model == 'vjepa' else model.state_dict(),
                'best_score': best_score,
                'config': config
            }, ckpt_path)
            print(f"  New best model saved! Score: {best_score:.4f} -> {ckpt_path}")
        
        # Log to W&B
        if args.wandb:
            wandb.log({
                'epoch': epoch,
                'train_loss': train_metrics['train_loss'],
                'val_loss': val_metrics['val_loss'],
                'pairwise_acc' if is_pairwise else 'vquala_score': score,
                'best_score': best_score
            })
        
        ultra_memory_cleanup()
    
    print(f"\nTraining completed! Best {'pairwise accuracy' if is_pairwise else 'VQualA score'}: {best_score:.4f}")


if __name__ == '__main__':
    main() 