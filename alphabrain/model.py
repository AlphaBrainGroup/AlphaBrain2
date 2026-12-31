from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor, nn

from .action_head import (
    ACTION_DIM,
    HORIZON,
    FlowMatchingHead,
    LayerwiseProjector,
    StateEncoder,
    project_context,
)
from .config import InferenceConfig
from .dit import WIDTH
from .vlm import QwenVL, Subtask

def select_medoid(actions: Tensor, count: int, steps: int) -> Tensor:
    candidates = actions.unflatten(0, (count, -1)).transpose(0, 1)
    prefix = candidates[:, :, :steps].float().flatten(2)
    best = torch.cdist(prefix, prefix).sum(-1).argmin(-1)
    return candidates[torch.arange(len(best), device=best.device), best]


class AlphaBrain(nn.Module):
    def __init__(self, checkpoint: Path, config: InferenceConfig, device: torch.device):
        super().__init__()
        self.config = config
        self.qwen_vl_interface = QwenVL(
            checkpoint / "processor", config.attention, config.single_video_placeholder
        )
        with torch.device("meta"):
            self.project_layers = LayerwiseProjector(
                self.qwen_vl_interface.hidden_size, config.projection_dtype
            )
            self.state_encoder = StateEncoder()
            self.frame_flag = nn.Embedding(3, WIDTH)
            self.action_model = FlowMatchingHead()
        self._load(checkpoint / "model.safetensors", device)
        self.eval().requires_grad_(False)

    def _load(self, path: Path, device: torch.device):
        tensors = {}
        with safe_open(path, framework="pt", device="cpu") as weights:
            for key in sorted(weights.keys()):
                dtype = torch.bfloat16 if key.startswith("qwen_vl_interface.") else torch.float32
                tensors[key] = weights.get_tensor(key).to(device=device, dtype=dtype)

        embedding = "qwen_vl_interface.model.model.language_model.embed_tokens.weight"
        tensors["qwen_vl_interface.model.lm_head.weight"] = tensors[embedding]
        self.load_state_dict(tensors, strict=True, assign=True)
        self.qwen_vl_interface.model.tie_weights()
        self.to(device)

    @torch.inference_mode()
    def forward(
        self,
        contents,
        state: Tensor,
        relative_time: Tensor,
        valid: Tensor,
        action_mask: Tensor,
        noise: Tensor,
        subtask: Subtask | None = None,
    ) -> Tensor:
        count = self.config.candidates
        expected = (count * len(contents), HORIZON, ACTION_DIM)
        if noise.shape != expected:
            raise ValueError(f"Expected noise shape {expected}, got {tuple(noise.shape)}")
        inputs = self.qwen_vl_interface.build_inputs(contents, state.device)
        if subtask is not None:
            self.qwen_vl_interface.append_subtask(inputs, subtask)
        hidden = self.qwen_vl_interface(inputs)
        context = project_context(self.project_layers, self.frame_flag, hidden, inputs["attention_mask"])
        fast = self.state_encoder(state, relative_time, valid)
        if count > 1:
            context = context.repeat_batch(count)
            fast = fast.repeat_batch(count)
        actions = self.action_model.sample(
            context, fast, action_mask.expand(len(noise), -1), noise, self.config.denoising_steps
        )
        if count == 1:
            return actions
        return select_medoid(actions, count, self.config.execution_steps)
