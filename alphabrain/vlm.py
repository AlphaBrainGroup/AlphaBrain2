# Qwen3-VL (Alibaba Cloud / Qwen Team) and Transformers (Hugging Face)
# are used under the Apache License 2.0.

from dataclasses import dataclass
from pathlib import Path

import torch
from accelerate import init_empty_weights
from torch import nn
from torchvision.transforms.v2 import functional as F
from transformers import AutoProcessor, Qwen3VLConfig, Qwen3VLForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize


def _image(item, processor):
    image = item["image"]
    size = processor.size
    shape = smart_resize(
        image.height,
        image.width,
        factor=processor.patch_size * processor.merge_size,
        min_pixels=4096 if item.get("own_size") else size["shortest_edge"],
        max_pixels=size["longest_edge"],
    )
    if shape != (image.height, image.width):
        pixels = F.resize(F.pil_to_tensor(image).contiguous(), list(shape), F.InterpolationMode.BICUBIC)
        image = F.to_pil_image(pixels)
    return {"type": "image", "image": image}


def _video_options(clips, size):
    options = {"do_sample_frames": False, "cap_pixels_per_frame": False}
    if "video_fps" in clips[0]:
        frames = len(clips[0]["video"])
        options["size"] = {k: size[k] * frames for k in ("shortest_edge", "longest_edge")}
        options["video_metadata"] = [
            {"fps": clip["video_fps"], "total_num_frames": frames, "frames_indices": list(range(frames))}
            for clip in clips
        ]
    else:
        options["do_resize"] = False
        options["video_metadata"] = [dict(clip["video_metadata"]) for clip in clips]
    return options


@dataclass
class Subtask:
    interval: int
    text: str = ""
    age: int = 0


class QwenVL(nn.Module):
    def __init__(self, source: Path, attention: str, single_video_placeholder: bool):
        super().__init__()
        config = Qwen3VLConfig.from_pretrained(source, local_files_only=True)
        self.hidden_size = config.text_config.hidden_size
        with init_empty_weights(include_buffers=False):
            self.model = Qwen3VLForConditionalGeneration._from_config(
                config, attn_implementation=attention, dtype=torch.bfloat16
            )
        self.processor = AutoProcessor.from_pretrained(source, backend="torchvision", local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        if single_video_placeholder:
            self.processor.chat_template = self.processor.chat_template.replace(
                "<|vision_start|><|video_pad|><|vision_end|>", "<|video_pad|>"
            )

    def build_inputs(self, contents: list[list[dict]], device: torch.device):
        processor = self.processor.image_processor
        messages = []
        clips = []
        for row in contents:
            items = [_image(item, processor) if item["type"] == "image" else item for item in row]
            clips.extend(item for item in row if item["type"] == "video")
            messages.append([{"role": "user", "content": items}])
        options = {"padding": True}
        if clips:
            options.update(images_kwargs={"do_resize": False}, videos_kwargs=_video_options(clips, processor.size))
        batch = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )
        return batch.to(device)

    def append_subtask(self, inputs, subtask: Subtask):
        tokenizer = self.processor.tokenizer
        end = tokenizer.convert_tokens_to_ids("<|im_end|>")
        truncated = False
        if subtask.age % subtask.interval == 0:
            generated = self.model.generate(
                **inputs, max_new_tokens=33, do_sample=False, num_beams=1, repetition_penalty=1.0,
                use_cache=True, eos_token_id=end, pad_token_id=tokenizer.pad_token_id,
                suppress_tokens=list(range(151669, 153717)), return_dict_in_generate=False,
            )
            tokens = generated[0, inputs["input_ids"].size(1):].tolist()
            if end in tokens:
                tokens = tokens[:tokens.index(end)]
            truncated = len(tokens) > 32
            subtask.text = tokenizer.decode(tokens[:32], skip_special_tokens=True)
        subtask.age += 1
        tokens = tokenizer.encode(subtask.text, add_special_tokens=False)
        suffix = tokens[:32] + ([] if truncated or len(tokens) > 32 else [end])
        for key in ("input_ids", "attention_mask", "mm_token_type_ids", "token_type_ids"):
            if key in inputs:
                values = suffix if key == "input_ids" else [int(key == "attention_mask")] * len(suffix)
                inputs[key] = torch.cat((inputs[key], inputs[key].new_tensor([values])), dim=1)

    def forward(self, inputs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=inputs["input_ids"].is_cuda):
            return self.model.model(**inputs, use_cache=False).last_hidden_state
