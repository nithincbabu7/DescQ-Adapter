"""Supplies helpers that MA-LMM/LAVIS imports but recent transformers releases removed.

Import this module before importing `lavis`. Nothing is changed if a helper already exists.
"""
import types
import sys

import torch
import transformers.pytorch_utils as pytorch_utils
from transformers.modeling_utils import PreTrainedModel


def find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
    mask = torch.ones(n_heads, head_size)
    heads = set(heads) - already_pruned_heads
    for head in heads:
        head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
        mask[head] = 0
    mask = mask.view(-1).contiguous().eq(1)
    index = torch.arange(len(mask))[mask].long()
    return heads, index


def get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
    if head_mask is not None:
        raise NotImplementedError("head_mask is not used by DescQ-Adapter")
    return [None] * num_hidden_layers


def _unsupported(*args, **kwargs):
    raise NotImplementedError("T5 model parallelism is not used by DescQ-Adapter")


if not hasattr(pytorch_utils, 'find_pruneable_heads_and_indices'):
    pytorch_utils.find_pruneable_heads_and_indices = find_pruneable_heads_and_indices
if not hasattr(PreTrainedModel, 'get_head_mask'):
    PreTrainedModel.get_head_mask = get_head_mask
if not hasattr(PreTrainedModel, 'all_tied_weights_keys'):
    # Newer releases set this in post_init(), which LAVIS models do not call. They tie no weights here.
    PreTrainedModel.all_tied_weights_keys = {}
try:
    from transformers.utils.model_parallel_utils import assert_device_map, get_device_map  # noqa: F401
except ImportError:
    _module = types.ModuleType('transformers.utils.model_parallel_utils')
    _module.assert_device_map = _unsupported
    _module.get_device_map = _unsupported
    sys.modules['transformers.utils.model_parallel_utils'] = _module
