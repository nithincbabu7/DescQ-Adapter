"""
Compact V-JEPA2 checkpoints: only the trained weights are stored (about 0.7 GB instead of
6.7 GB). The frozen video layers and the text encoder always come from Hugging Face.
"""

import torch


def trained_names(model) -> set:
    """Trained parameters: unfrozen video layers + head. The text encoder only ever runs without gradients."""
    return {n for n, p in model.named_parameters() if p.requires_grad and not n.startswith('tenc.')}


def trained_state_dict(model) -> dict:
    names = trained_names(model)
    return {k: v for k, v in model.state_dict().items() if k in names}


def load_checkpoint(model, path: str, map_location='cpu'):
    """Load a compact or an original (full) checkpoint; stop if a trained weight is missing."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state_dict = ckpt.get('model_state_dict', ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = sorted(set(missing) & trained_names(model))
    if missing or unexpected:
        raise RuntimeError(f"{path} does not match the model. Missing trained weights: {missing[:5]}, "
                           f"unexpected: {unexpected[:5]}")
