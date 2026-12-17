import av
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM

MODEL_ID = "google/gemma-4-31B-it"


def _count_video_frames(video_path: str) -> int:
    """Number of decodable frames, matching transformers' default (pyav) backend."""
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        if stream.frames > 0:
            return stream.frames
    # Rare containers don't store a frame count in metadata; decode to count.
    with av.open(video_path) as container:
        return sum(1 for _ in container.decode(video=0))


class GemmaVideoInferencer:
    def __init__(self, model_id: str = MODEL_ID, device_map="auto"):
        print(f"Loading model from {model_id} ...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype="auto",
            device_map=device_map,
        )
        self.model.eval()
        print("Model loaded.")

    def forward(self, video_path: str, prompt: str) -> dict:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": video_path},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        default_num_frames = getattr(self.processor.video_processor, "num_frames", 32)
        total_frames = _count_video_frames(video_path)
        num_frames = min(default_num_frames, total_frames)
        if num_frames < default_num_frames:
            print(f"  [FRAMES] {video_path}: only {total_frames} frames "
                  f"(< default {default_num_frames}); sampling all {num_frames} frames for this sample.")

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            num_frames=num_frames,
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            outputs = self.model.generate(**inputs, max_new_tokens=512, do_sample=False)

        response = self.processor.decode(outputs[0][input_len:], skip_special_tokens=False)
        return {"text": self.processor.parse_response(response)}
