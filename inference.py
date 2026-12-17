import argparse
import gc
import json
import os
import sys
import tempfile
from itertools import islice
from os.path import join

import torch  # must come before decord, or CUDA crashes
import torch.nn.functional as F
import decord
import pandas as pd

from fuse_predictions import fuse
from models.combined_model import AIVidAssessor
from qformer_video_train import load_trainable

# Scores new videos without any precomputed data. Models are loaded one after another to limit GPU memory.
# python inference.py --video a.mp4 b.mp4 --prompt "prompt of a" "prompt of b" --checkpoint_dir checkpoint/T2VQA-DB/t0200_v0050/S_00
# Use --csv videos.csv instead of --video and --prompt to read them from a CSV with the columns video and prompt.
# Add --prompt_only for the prompt-only ablation, which does not use Gemma.


def get_args():
    parser = argparse.ArgumentParser('DescQ-Adapter inference')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--csv', type=str, help='CSV file with the columns video and prompt')
    source.add_argument('--video', nargs='+', type=str, help='Video file(s)')
    parser.add_argument('--prompt', default=[], nargs='+', type=str, help='Generation prompt of each video. Only with --video')
    parser.add_argument('--checkpoint_dir', required=True, type=str,
                        help='Folder with gemma_desc_qformer.pth, reranker_head.pth, qualivision.pt and normalization.json. '
                             'With --prompt_only: prompt_qformer.pth and normalization_prompt_only.json instead of the first and last')
    parser.add_argument('--prompt_only', action='store_true',
                        help='Prompt-only ablation: the Q-Former reads the prompt instead of the Gemma descriptions')
    parser.add_argument('--batch_size', default=1, type=int,
                        help='Videos per batch in the ViT, Q-Former and QualiVision. Gemma and the reranker always take one at a time')
    parser.add_argument('--gemma_path', default='google/gemma-4-31B-it', type=str, help='Local folder or Hugging Face id')
    parser.add_argument('--reranker_path', default='./checkpoint/Qwen3-VL-Reranker-2B', type=str, help='Local folder or Hugging Face id')
    parser.add_argument('--output', default='', type=str, help='Optional JSON file for scores and descriptions')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch_size must be at least 1')
    if args.csv:
        if args.prompt:
            parser.error('--prompt cannot be used with --csv')
        df = pd.read_csv(args.csv, dtype=str, keep_default_na=False)
        missing = [c for c in ('video', 'prompt') if c not in df.columns]
        if missing or df.empty:
            parser.error(f"{args.csv} " + (f"has no column {' or '.join(missing)}" if missing else 'has no rows'))
        args.video, args.prompt = df['video'].tolist(), df['prompt'].tolist()
    return args


def free_memory():
    gc.collect()
    torch.cuda.empty_cache()


def predict(feature, checkpoint, batches):
    """Runs one Q-Former/reranker module on batches of inputs and returns one score per video."""
    model = AIVidAssessor('cuda', additional_features=[feature], is_eval=True)
    load_trainable(model, checkpoint, 'cuda')
    model = model.to('cuda').eval()
    scores = []
    with torch.no_grad():
        for x in batches:
            x = {k: v.to('cuda') if torch.is_tensor(v) else v for k, v in x.items()}
            scores += F.sigmoid(model(x)['quality_prediction']).flatten().tolist()
    return scores


def qformer_batches(videos, texts, batch_size):
    """Yields Q-Former inputs. ViT features are extracted batch by batch, so long lists do not fill the memory."""
    from qformer_video_features import extract_features, load_vit

    vit, transform = load_vit()
    features = extract_features(vit, transform, pd.DataFrame({'v': videos, 'prompt': ''}), '', batch_size=batch_size)
    for i in range(0, len(videos), batch_size):
        image = torch.stack([torch.from_numpy(f) for _, f in islice(features, batch_size)])
        yield {'image': image, **{k: t[i:i + batch_size] for k, t in texts.items()}}


def prompt_scores(videos, prompts, checkpoint, batch_size):
    scores = predict('video_qformer', checkpoint, qformer_batches(videos, {'text_input': prompts}, batch_size))
    free_memory()
    return scores


def description_scores(videos, prompts, checkpoint, gemma_path, batch_size):
    from generate_descriptions import describe, load_gemma

    gemma = load_gemma(gemma_path)
    descriptions = [describe(gemma, v, p) for v, p in zip(videos, prompts)]
    del gemma
    free_memory()

    texts = {
        'qwen3vl_quality_description': [d['prompt2']['content'] for d in descriptions],
        'qwen3vl_alignment_description': [d['prompt3']['content'] for d in descriptions],
    }
    scores = predict('qwen3vl_description', checkpoint, qformer_batches(videos, texts, batch_size))
    free_memory()
    return scores, descriptions


def reranker_scores(videos, prompts, checkpoint, reranker_path):
    from extract_reranker_embeddings import rerank
    from models.qwen3_vl_reranker import Qwen3VLReranker

    # LAVIS switches decord to torch tensors, which qwen-vl-utils cannot read
    decord.bridge.set_bridge('native')
    reranker = Qwen3VLReranker(model_name_or_path=reranker_path)
    embeddings = [rerank(reranker, v, p)[1] for v, p in zip(videos, prompts)]
    del reranker
    decord.bridge.set_bridge('torch')
    free_memory()
    return predict('alignment', checkpoint, [{'alignment_feature': torch.from_numpy(e)[None]} for e in embeddings])


def qualivision_scores(videos, prompts, checkpoint, batch_size):
    sys.path.insert(0, join(os.path.dirname(os.path.abspath(__file__)), 'QualiVision'))
    from src.config.config import VJEPA_CONFIG
    from src.models.vjepa_model import VJEPAModel
    from src.utils.checkpoint import load_checkpoint
    from src.utils.dataset import create_test_loader

    model = VJEPAModel(VJEPA_CONFIG["video_encoder"], VJEPA_CONFIG["text_encoder"], VJEPA_CONFIG["freeze_ratio"])
    load_checkpoint(model, checkpoint)
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
        csv = join(tmp, 'videos.csv')
        # A blank prompt is stored as a space, because an empty cell would be read back as "nan"
        pd.DataFrame({'video_name': videos, 'Prompt': [p if p.strip() else ' ' for p in prompts]}).to_csv(csv, index=False)
        loader = create_test_loader(test_csv=csv, test_video_dir='/', batch_size=batch_size, num_frames=VJEPA_CONFIG["num_frames"],
                                    resolution=VJEPA_CONFIG["video_resolution"][0],
                                    video_processor=model.vproc, text_encoder=model.tenc)
        scores = []
        with torch.no_grad(), torch.cuda.amp.autocast():
            for batch in loader:
                scores += model(batch['pixel_values_videos'], batch['text_emb'])[:, -1].tolist()
    del model, loader
    free_memory()
    return scores


def main(args):
    if len(args.video) != len(args.prompt):
        raise ValueError(f"{len(args.video)} videos but {len(args.prompt)} prompts")
    videos = [os.path.abspath(v) for v in args.video]
    for v in videos:
        decord.VideoReader(v)  # fail early on missing or unreadable files
    normalization = 'normalization_prompt_only.json' if args.prompt_only else 'normalization.json'
    with open(join(args.checkpoint_dir, normalization)) as f:
        params = json.load(f)

    scores = {}
    if args.prompt_only:
        scores['prompt_qformer'] = prompt_scores(videos, args.prompt, join(args.checkpoint_dir, 'prompt_qformer.pth'), args.batch_size)
    else:
        scores['gemma_desc_qformer'], descriptions = description_scores(
            videos, args.prompt, join(args.checkpoint_dir, 'gemma_desc_qformer.pth'), args.gemma_path, args.batch_size)
    scores['reranker_head'] = reranker_scores(
        videos, args.prompt, join(args.checkpoint_dir, 'reranker_head.pth'), args.reranker_path)
    scores['qualivision'] = qualivision_scores(videos, args.prompt, join(args.checkpoint_dir, 'qualivision.pt'), args.batch_size)
    combined, normalized, _ = fuse(scores, params)

    results = []
    for i, video in enumerate(args.video):
        results.append({
            'video': video, 'prompt': args.prompt[i], 'score': float(combined[i]),
            'module_scores': {m: float(s[i]) for m, s in normalized.items()},
        })
        if not args.prompt_only:
            results[-1]['quality_description'] = descriptions[i]['prompt2']['content']
            results[-1]['alignment_description'] = descriptions[i]['prompt3']['content']
        print(f"{video}: {combined[i]:.4f}")
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)


if __name__=='__main__':
    main(get_args())
