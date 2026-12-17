#!/usr/bin/env python3
"""
Shrink an original V-JEPA2 checkpoint to its trained weights.

Every tensor that is dropped is first checked to be identical to the public pretrained
weight. The original file is never modified.

Usage:
    python scripts/convert_checkpoint.py --input vjepa_best.pt --output small/vjepa_best.pt
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.config import VJEPA_CONFIG
from src.models.vjepa_model import VJEPAModel
from src.utils.checkpoint import trained_names


def main():
    parser = argparse.ArgumentParser(description="Shrink an original V-JEPA2 checkpoint")
    parser.add_argument('--input', nargs='+', required=True, help='Original checkpoint(s)')
    parser.add_argument('--output', nargs='+', required=True, help='New file(s), one per input')
    args = parser.parse_args()
    if len(args.input) != len(args.output):
        parser.error("--input and --output need the same number of files")
    for path in args.output:
        if os.path.exists(path):
            parser.error(f"{path} already exists")

    model = VJEPAModel(VJEPA_CONFIG["video_encoder"], VJEPA_CONFIG["text_encoder"],
                       VJEPA_CONFIG["freeze_ratio"], device='cpu')
    public, keep = model.state_dict(), trained_names(model)

    for src, dst in zip(args.input, args.output):
        ckpt = torch.load(src, map_location='cpu', weights_only=False, mmap=True)
        state_dict = ckpt['model_state_dict']
        if set(state_dict) != set(public):
            raise SystemExit(f"{src}: parameter names differ from the model, e.g. {sorted(set(state_dict) ^ set(public))[:5]}")
        changed = [k for k, v in state_dict.items() if k not in keep and not torch.equal(v, public[k])]
        if changed:
            raise SystemExit(f"{src}: not converted, {len(changed)} frozen tensors differ from the public weights: {changed[:5]}")
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        torch.save({
            'epoch': ckpt.get('epoch'),
            'model_state_dict': {k: v.clone() for k, v in state_dict.items() if k in keep},
            'best_score': ckpt.get('best_score'),
            'config': ckpt.get('config'),
        }, dst)
        print(f"✓ {src} -> {dst} ({os.path.getsize(src) / 1e9:.2f} GB -> {os.path.getsize(dst) / 1e9:.2f} GB, "
              f"{len(state_dict) - len(keep)} dropped tensors verified)")


if __name__ == '__main__':
    main()
