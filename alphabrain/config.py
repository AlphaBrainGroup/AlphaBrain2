from dataclasses import dataclass

import torch

from .adapters import Adapter, Libero, RoboCasa, RoboDojo, RoboTwin


@dataclass(frozen=True)
class InferenceConfig:
    adapter: type[Adapter]
    attention: str
    denoising_steps: int
    execution_steps: int
    candidates: int = 1
    projection_dtype: torch.dtype = torch.bfloat16
    single_video_placeholder: bool = False


CONFIGS = {
    "libero": InferenceConfig(Libero, "flash_attention_2", 10, 11),
    "robotwin": InferenceConfig(
        RoboTwin,
        "sdpa",
        20,
        16,
        projection_dtype=torch.float32,
        single_video_placeholder=True,
    ),
    "robodojo": InferenceConfig(RoboDojo, "flash_attention_2", 10, 16),
    "robocasa": InferenceConfig(RoboCasa, "flash_attention_2", 10, 15, candidates=5),
}
