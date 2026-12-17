import models.transformers_compat  # noqa: F401  (must come before lavis)
from lavis.models import load_model_and_preprocess
import torch
import torch.nn as nn


class AIVidAssessor(nn.Module):
    """Predicts one quality logit per video from precomputed features.

    additional_features:
        'qwen3vl_description': two Q-Formers, one per MLLM description (quality, alignment)
        'alignment':           linear projection of the Qwen3-VL-Reranker-2B embedding
        'video_qformer':       one Q-Former that reads the text prompt (prompt-only ablation)

    Attribute names are part of the checkpoint format. Do not rename them.
    """

    def __init__(self, device, additional_features, is_eval=True, num_frames=80, memory_bank_length=20):
        super().__init__()
        self.additional_features = additional_features
        self.regressor_dimension = 0

        def load_qformer():
            qformer, _, _ = load_model_and_preprocess(
                name="blip2_vicuna_instruct_malmm",
                model_type="vicuna7b",
                is_eval=is_eval,
                device=device,
                memory_bank_length=memory_bank_length,
                num_frames=num_frames,
            )
            # The ViT is not needed: its features are precomputed
            del qformer.visual_encoder
            del qformer.ln_vision
            return qformer

        if 'video_qformer' in additional_features:
            self.video_qformer = load_qformer()
            self.regressor_dimension += 768

        if 'alignment' in additional_features:
            self.alignment_proj = nn.Linear(2048, 768)
            self.regressor_dimension += 768

        if 'qwen3vl_description' in additional_features:
            self.qwen3vl_description_quality_qformer = load_qformer()
            self.qwen3vl_description_quality_qformer.max_txt_len = 512
            self.qwen3vl_description_alignment_qformer = load_qformer()
            self.qwen3vl_description_alignment_qformer.max_txt_len = 512
            self.qwen3vl_description_final_proj = nn.Linear(768 * 2, 768)
            self.regressor_dimension += 768

        self.quality_regressor = nn.Linear(self.regressor_dimension, 1)

    def forward(self, data_input):
        feature_parts = []

        if 'video_qformer' in self.additional_features:
            video_qformer_output = self.video_qformer(data_input, input_format='precomputed_video_features')
            feature_parts.append(video_qformer_output['vl_features'])

        if 'alignment' in self.additional_features:
            feature_parts.append(self.alignment_proj(data_input['alignment_feature']))

        if 'qwen3vl_description' in self.additional_features:
            vid_feats = data_input['image']  # (B, T, 257, 1408) precomputed ViT features
            q_feat = self.qwen3vl_description_quality_qformer(
                {"image": vid_feats, "text_input": data_input['qwen3vl_quality_description']},
                input_format='precomputed_video_features'
            )['vl_features']  # (B, 768)
            a_feat = self.qwen3vl_description_alignment_qformer(
                {"image": vid_feats, "text_input": data_input['qwen3vl_alignment_description']},
                input_format='precomputed_video_features'
            )['vl_features']  # (B, 768)
            feature_parts.append(self.qwen3vl_description_final_proj(torch.cat([q_feat, a_feat], dim=1)))

        final_features = torch.cat(feature_parts, dim=1)
        return {'quality_prediction': self.quality_regressor(final_features)}
