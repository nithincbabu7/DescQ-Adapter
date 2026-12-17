"""
Dataset utilities for QualiVision video quality assessment.

This module provides dataset classes and data loading utilities for the
VQualA 2025 challenge dataset.
"""

import os
import gc
import json
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.transforms.functional import convert_image_dtype
import decord
from decord import VideoReader
import cv2
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoVideoProcessor

# Set decord bridge to torch for better integration
decord.bridge.set_bridge('torch')


class TaobaoVDDataset(Dataset):
    """
    Dataset class for TaobaoVD-GC video quality assessment dataset.
    
    This dataset handles video loading, frame sampling, and preprocessing
    for both DOVER++ (640x640) and V-JEPA2 (384x384) models.
    """
    
    MOS_COLS = ['Traditional_MOS', 'Alignment_MOS', 'Aesthetic_MOS', 'Temporal_MOS', 'Overall_MOS']

    # Maps a --text_input choice onto the key inside each video's
    # gemma-4-31B_generations.json ('prompt2' = quality, 'prompt3' = alignment).
    _GEMMA_KEY = {
        'gemma_quality_description': 'prompt2',
        'gemma_alignment_description': 'prompt3',
    }

    def __init__(self,
                 csv_file: str,
                 video_dir: str,
                 num_frames: int = 64,
                 resolution: int = 640,
                 mode: str = 'train',
                 video_processor: Optional[AutoVideoProcessor] = None,
                 video_col: str = 'video_name',
                 prompt_col: str = 'Prompt',
                 target_cols: Optional[List[str]] = None,
                 target_scale: float = 1.0,
                 target_offset: float = 0.0,
                 broadcast_target: bool = False,
                 pairwise: bool = False,
                 v1_col: str = 'v1',
                 v2_col: str = 'v2',
                 gt_col: str = 'gt',
                 text_input: str = 'prompt',
                 gemma_path_template: Optional[str] = None,
                 dataset_name: Optional[str] = None):
        """
        Initialize the video quality dataset.

        Args:
            csv_file: Path to CSV file with labels
            video_dir: Directory containing video files (videos referenced by
                       ``video_col`` are resolved relative to this directory)
            num_frames: Number of frames to sample from each video
            resolution: Target resolution for videos
            mode: Dataset mode ('train', 'val', 'test')
            video_processor: Optional video processor for V-JEPA2
            video_col: CSV column holding the (relative) video path
            prompt_col: CSV column holding the text prompt
            target_cols: CSV column(s) holding the ground-truth label(s). Defaults
                         to the 5 TaobaoVD MOS columns. May be a single column for
                         single-target regression (see ``broadcast_target``).
            target_scale: Multiplier applied to raw targets (e.g. 4.0 for 0-1 -> 1-5)
            target_offset: Offset added after scaling (e.g. 1.0 for 0-1 -> 1-5)
            broadcast_target: If True and a single target column is given, repeat the
                              (rescaled) scalar across all 5 model head positions so the
                              5-dim loss/eval contract is preserved and the Overall
                              (last) dim carries the quality score.
            pairwise: If True, this is a pairwise-preference dataset (e.g. DynamicEval):
                      each row holds two videos (``v1_col``/``v2_col``) + a binary ``gt_col``
                      (0 -> v1 better, 1 -> v2 better) and ``__getitem__`` returns both videos
                      plus ``gt`` instead of a 5-dim MOS target.
            v1_col/v2_col/gt_col: pairwise column names (used only when ``pairwise`` is True).
            text_input: Which text the text encoder should see -- ``'prompt'`` (the
                        generation prompt, default / current behavior) or one of the
                        Gemma description modes (``'gemma_quality_description'`` ->
                        prompt2, ``'gemma_alignment_description'`` -> prompt3). The
                        gemma modes load per-video JSON described by ``gemma_path_template``.
            gemma_path_template: Path template with ``{dataset}``/``{vid_name}`` placeholders
                        for the Gemma description JSON (required for the gemma modes).
            dataset_name: Registry dataset name, substituted into ``{dataset}`` above.
        """
        self.df = pd.read_csv(csv_file)
        self.video_dir = Path(video_dir)
        self.num_frames = num_frames
        self.resolution = resolution
        self.mode = mode
        self.video_processor = video_processor
        self.video_col = video_col
        self.prompt_col = prompt_col
        self.target_cols = list(target_cols) if target_cols is not None else list(self.MOS_COLS)
        self.target_scale = target_scale
        self.target_offset = target_offset
        self.broadcast_target = broadcast_target
        self.pairwise = pairwise
        self.v1_col = v1_col
        self.v2_col = v2_col
        self.gt_col = gt_col
        self.text_input = text_input
        self.gemma_path_template = gemma_path_template
        self.dataset_name = dataset_name
        if text_input != 'prompt' and text_input not in self._GEMMA_KEY:
            raise ValueError(f"Unknown text_input '{text_input}'. "
                             f"Choices: 'prompt', {list(self._GEMMA_KEY)}")

        # Video transforms - no normalization for quality assessment
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((resolution, resolution)),
            transforms.ToTensor(),  # Converts to [0,1] range
        ])

        # Check if we have ground truth labels (pairwise sets carry a binary gt column
        # instead of the 5 MOS columns, so the regression label check doesn't apply).
        self.has_labels = (not pairwise) and all(col in self.df.columns for col in self.target_cols)

        print(f"Dataset initialized:")
        print(f"  Mode: {mode}")
        print(f"  Pairwise: {pairwise}")
        print(f"  Has labels: {self.has_labels}")
        print(f"  Target cols: {self.target_cols} (scale={target_scale}, offset={target_offset})")
        print(f"  Samples: {len(self.df)}")
        print(f"  Resolution: {resolution}x{resolution}")
        print(f"  Frames per video: {num_frames}")
        print(f"  Video processor: {'V-JEPA2' if video_processor else 'Manual'}")
        print(f"  Text input: {text_input}")
    
    def _sample_frames_manual(self, video_path: Path) -> torch.Tensor:
        """
        Sample frames from video manually and resize to target resolution.
        Used for DOVER++ model.
        """
        try:
            vr = VideoReader(str(video_path))
            total_frames = len(vr)
            
            # Sample frames uniformly
            if total_frames <= self.num_frames:
                indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
            else:
                indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
            
            indices = np.clip(indices, 0, total_frames - 1)
            frames = vr.get_batch(indices)  # Shape: (T, H, W, C)
            
            # Transform each frame
            transformed_frames = []
            for i in range(frames.shape[0]):
                frame = frames[i].numpy().astype(np.uint8)
                transformed_frame = self.transform(frame)
                transformed_frames.append(transformed_frame)
            
            # Stack frames: (T, C, H, W)
            video_tensor = torch.stack(transformed_frames)
            
            # Rearrange to (C, T, H, W) for 3D CNN
            video_tensor = video_tensor.permute(1, 0, 2, 3)
            
            return video_tensor
            
        except Exception as e:
            print(f"Error reading video {video_path}: {e}")
            # Return dummy tensor with correct shape
            return torch.zeros((3, self.num_frames, self.resolution, self.resolution), dtype=torch.float32)
    
    def _sample_frames_processor(self, video_path: Path) -> torch.Tensor:
        """
        Sample frames from video using video processor.
        Used for V-JEPA2 model.
        """
        try:
            vr = VideoReader(str(video_path))
            total_frames = len(vr)
            
            # Sample frames uniformly
            if total_frames <= self.num_frames:
                indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
            else:
                indices = np.linspace(0, total_frames - 1, self.num_frames).astype(int)
            
            indices = np.clip(indices, 0, total_frames - 1)
            frames = vr.get_batch(indices)  # Shape: (T, H, W, C)
            
            # Convert to numpy and process
            frames_np = frames.numpy()
            
            # Process with video processor
            processed = self.video_processor(
                list(frames_np),
                return_tensors="pt"
            )
            
            return processed["pixel_values_videos"][0]  # Remove batch dimension
            
        except Exception as e:
            print(f"Error reading video {video_path}: {e}")
            # Return dummy tensor matching the processor output orientation (T, C, H, W)
            return torch.zeros((self.num_frames, 3, self.resolution, self.resolution), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a single sample from the dataset.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing frames, prompt, video_name, and optional labels
        """
        row = self.df.iloc[idx]

        if self.pairwise:
            return self._getitem_pairwise(row)

        video_path = self.video_dir / str(row[self.video_col])

        # Sample and transform frames
        if self.video_processor is not None:
            frames = self._sample_frames_processor(video_path)
        else:
            frames = self._sample_frames_manual(video_path)

        result = {
            "frames": frames,
            "prompt": self._resolve_text(str(row[self.video_col]), str(row[self.prompt_col])),
            "video_name": str(row[self.video_col])
        }

        if self.has_labels:
            # Training/validation mode - include labels
            raw = pd.to_numeric(row[self.target_cols], errors="coerce").fillna(0.5).astype(np.float32).values
            raw = raw * self.target_scale + self.target_offset
            if self.broadcast_target and len(self.target_cols) == 1:
                # Single quality target -> broadcast across all 5 head positions so the
                # hybrid loss / evaluate (which read all 5 dims / the Overall dim) work
                # unchanged.
                labels = np.full(5, raw[0], dtype=np.float32)
            elif len(raw) == 5:
                labels = raw
            else:
                # Pad/truncate to 5, placing available targets first.
                labels = np.full(5, raw[-1] if len(raw) else 3.0, dtype=np.float32)
                labels[:min(5, len(raw))] = raw[:5]
            result["labels"] = torch.tensor(labels, dtype=torch.float32)
        else:
            # Test mode - no labels available
            result["labels"] = torch.zeros(5, dtype=torch.float32)

        return result

    def _sample_frames(self, video_path: Path) -> torch.Tensor:
        """Sample frames via the V-JEPA2 processor or the manual DOVER path."""
        if self.video_processor is not None:
            return self._sample_frames_processor(video_path)
        return self._sample_frames_manual(video_path)

    def _resolve_text(self, video_rel_path: str, fallback_prompt: str) -> str:
        """
        Return the text to feed the text encoder for one video.

        For ``text_input == 'prompt'`` this is just the generation prompt. For the gemma
        modes it loads the per-video ``gemma-4-31B_generations.json`` (path derived from
        ``gemma_path_template`` with the video path's extension stripped) and returns the
        quality (prompt2) or alignment (prompt3) description. Missing/unreadable
        descriptions fall back to the original prompt so a stray gap never crashes a run.
        """
        if self.text_input == 'prompt':
            return fallback_prompt
        vid_name = str(Path(video_rel_path).with_suffix(''))
        path = self.gemma_path_template.format(dataset=self.dataset_name, vid_name=vid_name)
        try:
            with open(path) as f:
                return json.load(f)[self._GEMMA_KEY[self.text_input]]["content"]
        except Exception as e:
            print(f"Warning: gemma description unavailable ({path}): {e}; using prompt")
            return fallback_prompt

    def _getitem_pairwise(self, row) -> Dict[str, Any]:
        """
        Pairwise sample: load both videos in the pair plus the binary preference label.

        Returns ``frames_v1``/``frames_v2`` (one per video, sharing the prompt) and
        ``gt`` (0.0 -> v1 better, 1.0 -> v2 better). The 5-dim MOS ``labels`` contract
        does not apply here; the BCE loss/eval path keys off ``gt`` instead.
        """
        frames_v1 = self._sample_frames(self.video_dir / str(row[self.v1_col]))
        frames_v2 = self._sample_frames(self.video_dir / str(row[self.v2_col]))
        # Resolve text per video: in gemma modes v1 and v2 get their own descriptions;
        # in 'prompt' mode both collapse to the shared generation prompt.
        return {
            "frames_v1": frames_v1,
            "frames_v2": frames_v2,
            "prompt": self._resolve_text(str(row[self.v1_col]), str(row[self.prompt_col])),
            "prompt_v2": self._resolve_text(str(row[self.v2_col]), str(row[self.prompt_col])),
            "gt": float(row[self.gt_col]),
            "video_name": f"{row[self.v1_col]}|{row[self.v2_col]}",
        }


class OptimizedGPUCollate:
    """
    Optimized collate function for GPU processing with text encoding.
    
    This class handles batching of video data and text encoding,
    optimizing for GPU memory usage and processing speed.
    """
    
    def __init__(self, 
                 video_processor: Optional[AutoVideoProcessor] = None,
                 text_encoder: Optional[SentenceTransformer] = None,
                 device: str = 'cuda',
                 max_frames: int = 64):
        """
        Initialize the collate function.
        
        Args:
            video_processor: Optional video processor for V-JEPA2
            text_encoder: Text encoder for prompt processing
            device: Device to place tensors on
            max_frames: Maximum number of frames per video
        """
        self.video_processor = video_processor
        self.text_encoder = text_encoder
        self.device = device
        self.max_frames = max_frames
        
        print(f"OptimizedGPUCollate initialized:")
        print(f"  Device: {device}")
        print(f"  Max frames: {max_frames}")
        print(f"  Video processor: {'V-JEPA2' if video_processor else 'Manual'}")
        print(f"  Text encoder: {'Available' if text_encoder else 'None'}")
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate a batch of samples.
        
        Args:
            batch: List of samples from dataset
            
        Returns:
            Batched data dictionary
        """
        if "frames_v1" in batch[0]:
            return self._call_pairwise(batch)

        # Extract components
        frames_list = [item["frames"] for item in batch]
        prompts = [item["prompt"] for item in batch]
        video_names = [item["video_name"] for item in batch]
        labels_list = [item["labels"] for item in batch]
        
        # Stack frames
        frames = torch.stack(frames_list, dim=0)

        if frames.dim() != 5:
            raise ValueError(f"Unexpected frame tensor shape: {frames.shape}")

        # The two model families want different layouts, so key off which frame
        # path produced the batch rather than guessing from the channel dim:
        #   - V-JEPA2 (processor path): frames are (B, T, C, H, W). The HF VJEPA2
        #     model expects exactly this and swaps frames<->channels itself inside
        #     its embeddings (modeling_vjepa2.py), so pass it through untouched.
        #     Permuting here would make the model double-swap and feed conv3d a
        #     64-"channel" tensor.
        #   - DOVER (manual path): frames are (C, T, H, W) -> (B, C, T, H, W),
        #     already the layout its 3D CNN backbone wants.
        pixel_values_videos = frames
        
        # Move to device
        pixel_values_videos = pixel_values_videos.to(self.device)
        
        # Encode text
        text_emb = None
        if self.text_encoder is not None:
            try:
                with torch.no_grad():
                    text_emb = self.text_encoder.encode(
                        prompts,
                        convert_to_tensor=True,
                        normalize_embeddings=True,
                        device=self.device,
                        batch_size=len(prompts)
                    )
            except Exception as e:
                print(f"Warning: Text encoding failed: {e}")
                # Create dummy text embeddings
                text_dim = 768  # Default BGE dimension
                text_emb = torch.zeros(len(prompts), text_dim, device=self.device)
        
        # Stack labels
        labels = torch.stack(labels_list, dim=0).to(self.device)
        
        # Clean up memory
        del frames_list
        # torch.cuda.empty_cache()
        
        return {
            "pixel_values_videos": pixel_values_videos,
            "text_emb": text_emb,
            "labels": labels,
            "video_names": video_names,
            "prompts": prompts  # Keep original prompts for debugging
        }

    def _call_pairwise(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate a pairwise batch. The two videos in each pair are concatenated into a
        single ``(2B, ...)`` tensor (``[v1...; v2...]``) so the model ``forward`` call site
        stays unchanged; the BCE loss/eval splits the ``(2B, 5)`` output back into the two
        halves. The shared prompt embedding is duplicated to match. Returns ``gt`` (B,)
        and, deliberately, **no** ``labels`` key -- that absence is how the training/eval
        loops detect the pairwise path.
        """
        v1_frames = [item["frames_v1"] for item in batch]
        v2_frames = [item["frames_v2"] for item in batch]
        prompts_v1 = [item["prompt"] for item in batch]
        prompts_v2 = [item["prompt_v2"] for item in batch]
        video_names = [item["video_name"] for item in batch]
        gt_list = [item["gt"] for item in batch]

        # [v1...; v2...] along the batch dim -> (2B, C/T, T/C, H, W)
        frames = torch.cat([torch.stack(v1_frames, dim=0),
                            torch.stack(v2_frames, dim=0)], dim=0)
        if frames.dim() != 5:
            raise ValueError(f"Unexpected frame tensor shape: {frames.shape}")
        pixel_values_videos = frames.to(self.device)

        # Encode the v1 and v2 texts separately, then concatenate as [v1...; v2...] so the
        # embedding rows line up with the stacked frames. The V-JEPA2 head pairs row i's
        # video with row i's text only (no cross-attention), so each video sees its own
        # description. In 'prompt' mode the two lists are identical -> same as before.
        if self.text_encoder is None:
            raise ValueError("Pairwise collate requires a text encoder (V-JEPA2 path).")
        prompts = prompts_v1 + prompts_v2  # matches the [v1...; v2...] row order
        try:
            with torch.no_grad():
                text_emb = self.text_encoder.encode(
                    prompts,
                    convert_to_tensor=True,
                    normalize_embeddings=True,
                    device=self.device,
                    batch_size=len(prompts)
                )
        except Exception as e:
            print(f"Warning: Text encoding failed: {e}")
            text_emb = torch.zeros(len(prompts), 768, device=self.device)

        gt = torch.tensor(gt_list, dtype=torch.float32, device=self.device)  # (B,)

        del v1_frames, v2_frames

        return {
            "pixel_values_videos": pixel_values_videos,
            "text_emb": text_emb,
            "gt": gt,
            "video_names": video_names,
            "prompts": prompts
        }


def create_data_loaders(train_csv: str,
                       val_csv: str,
                       train_video_dir: str,
                       val_video_dir: str,
                       batch_size: int = 4,
                       num_frames: int = 64,
                       resolution: int = 640,
                       video_processor: Optional[AutoVideoProcessor] = None,
                       text_encoder: Optional[SentenceTransformer] = None,
                       device: str = 'cuda',
                       num_workers: int = 0,
                       dataset_kwargs: Optional[Dict[str, Any]] = None) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation data loaders.

    Args:
        train_csv: Path to training CSV file
        val_csv: Path to validation CSV file
        train_video_dir: Directory containing training videos
        val_video_dir: Directory containing validation videos
        batch_size: Batch size for data loading
        num_frames: Number of frames per video
        resolution: Target resolution
        video_processor: Optional video processor
        text_encoder: Optional text encoder
        device: Device for processing
        num_workers: Number of worker processes
        dataset_kwargs: Extra kwargs forwarded to TaobaoVDDataset (column names,
                        target_scale/offset, broadcast_target, ...)

    Returns:
        Tuple of (train_loader, val_loader)
    """
    dataset_kwargs = dataset_kwargs or {}
    # Create datasets
    train_dataset = TaobaoVDDataset(
        csv_file=train_csv,
        video_dir=train_video_dir,
        num_frames=num_frames,
        resolution=resolution,
        mode='train',
        video_processor=video_processor,
        **dataset_kwargs
    )

    val_dataset = TaobaoVDDataset(
        csv_file=val_csv,
        video_dir=val_video_dir,
        num_frames=num_frames,
        resolution=resolution,
        mode='val',
        video_processor=video_processor,
        **dataset_kwargs
    )
    
    # Create collate function
    collate_fn = OptimizedGPUCollate(
        video_processor=video_processor,
        text_encoder=text_encoder,
        device=device,
        max_frames=num_frames
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=False,  # collate already returns CUDA tensors; pinning them is invalid
        persistent_workers=True if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=False,  # collate already returns CUDA tensors; pinning them is invalid
        persistent_workers=True if num_workers > 0 else False
    )
    
    print(f"Data loaders created:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches: {len(val_loader)}")
    print(f"  Batch size: {batch_size}")
    print(f"  Num workers: {num_workers}")
    
    return train_loader, val_loader


def create_test_loader(test_csv: str,
                      test_video_dir: str,
                      batch_size: int = 1,
                      num_frames: int = 64,
                      resolution: int = 640,
                      video_processor: Optional[AutoVideoProcessor] = None,
                      text_encoder: Optional[SentenceTransformer] = None,
                      device: str = 'cuda',
                      dataset_kwargs: Optional[Dict[str, Any]] = None) -> DataLoader:
    """
    Create test data loader.

    Args:
        test_csv: Path to test CSV file
        test_video_dir: Directory containing test videos
        batch_size: Batch size for data loading
        num_frames: Number of frames per video
        resolution: Target resolution
        video_processor: Optional video processor
        text_encoder: Optional text encoder
        device: Device for processing
        dataset_kwargs: Extra kwargs forwarded to TaobaoVDDataset (column names,
                        target_scale/offset, broadcast_target, ...)

    Returns:
        Test data loader
    """
    dataset_kwargs = dataset_kwargs or {}
    # Create test dataset
    test_dataset = TaobaoVDDataset(
        csv_file=test_csv,
        video_dir=test_video_dir,
        num_frames=num_frames,
        resolution=resolution,
        mode='test',
        video_processor=video_processor,
        **dataset_kwargs
    )
    
    # Create collate function
    collate_fn = OptimizedGPUCollate(
        video_processor=video_processor,
        text_encoder=text_encoder,
        device=device,
        max_frames=num_frames
    )
    
    # Create test loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,  # Use single worker for test
        pin_memory=False  # collate already returns CUDA tensors; pinning them is invalid
    )
    
    print(f"Test loader created:")
    print(f"  Test batches: {len(test_loader)}")
    print(f"  Batch size: {batch_size}")
    
    return test_loader 