# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Action expert adapted from NVIDIA Isaac-GR00T and starVLA.
# Modified by Jinhui YE (HKUST) for starVLA and adapted for AlphaBrain 2.0 inference.

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .dit import DEPTH, WIDTH, DiT

ACTION_DIM = 80
HORIZON = 50


@dataclass
class FastTokens:
    tokens: Tensor
    token_valid: Tensor
    time_range: Tensor
    token_type: Tensor

    def repeat_batch(self, k: int):
        return FastTokens(
            self.tokens.repeat(k, 1, 1),
            self.token_valid.repeat(k, 1),
            self.time_range.repeat(k, 1, 1),
            self.token_type.repeat(k, 1),
        )


@dataclass
class TaskContext:
    layer_features: list[Tensor | None]
    attention_mask: Tensor
    time_condition: Tensor

    def repeat_batch(self, k: int):
        return TaskContext(
            [None if x is None else x.repeat(k, 1, 1) for x in self.layer_features],
            self.attention_mask.repeat(k, 1),
            self.time_condition.repeat(k, 1),
        )


class MLP(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, WIDTH)
        self.layer2 = nn.Linear(WIDTH, output_dim)

    def forward(self, x):
        return self.layer2(torch.relu(self.layer1(x)))


class StateEncoder(MLP):
    def __init__(self):
        super().__init__(ACTION_DIM, WIDTH)

    def forward(self, state: Tensor, relative_time: Tensor, valid: Tensor) -> FastTokens:
        time_range = relative_time[..., None].expand(-1, -1, 2)
        return FastTokens(
            super().forward(state), valid, time_range, torch.zeros_like(valid, dtype=torch.long)
        )


class LayerwiseProjector(nn.ModuleList):
    def __init__(self, input_dim: int, output_dtype: torch.dtype):
        super().__init__(
            nn.Sequential(nn.LayerNorm(input_dim), nn.Linear(input_dim, WIDTH)) if i % 2 == 0 else None
            for i in range(DEPTH)
        )
        self.output_dtype = output_dtype

    def forward(self, hidden: Tensor) -> list[Tensor | None]:
        hidden = hidden.float()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=hidden.is_cuda):
            return [None if proj is None else proj(hidden).to(self.output_dtype) for proj in self]


def project_context(project_layers, frame_flag, hidden, attention_mask) -> TaskContext:
    flags = attention_mask.new_full((hidden.size(0),), 2, dtype=torch.long)
    return TaskContext(project_layers(hidden), attention_mask.bool(), frame_flag(flags))


def sinusoidal_features(values: Tensor, width: int) -> Tensor:
    half = width // 2
    freq = torch.arange(half, dtype=torch.float32, device=values.device)
    angles = values.float()[..., None] * (-freq * (math.log(10000.0) / half)).exp()
    return torch.cat((angles.sin(), angles.cos()), dim=-1)


class ActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(ACTION_DIM, WIDTH)
        self.layer2 = nn.Linear(2 * WIDTH, WIDTH)
        self.layer3 = nn.Linear(WIDTH, WIDTH)

    def forward(self, actions, timestep):
        time = sinusoidal_features(timestep, WIDTH)[:, None].expand(-1, actions.size(1), -1)
        mixed = self.layer2(torch.cat((self.layer1(actions.float()), time), dim=-1))
        return self.layer3(mixed * torch.sigmoid(mixed))


class FastTimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = MLP(128, WIDTH)

    def forward(self, time_range):
        phase = time_range.float() * (2.0 * torch.pi * 1000.0)
        return self.projection(sinusoidal_features(phase, 64).flatten(-2))


class FlowMatchingHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = DiT()
        self.action_encoder = ActionEncoder()
        self.action_decoder = MLP(WIDTH, ACTION_DIM)
        self.future_tokens = nn.Embedding(32, WIDTH)
        self.position_embedding = nn.Embedding(1024, WIDTH)
        self.fast_type_embedding = nn.Embedding(1, WIDTH)
        self.fast_time_embedding = FastTimeEmbedding()

    def _predict_velocity(self, context, actions, timestep, fast_tokens):
        batch, horizon = actions.shape[:2]
        state = fast_tokens.tokens + self.fast_type_embedding(fast_tokens.token_type)
        state = state + self.fast_time_embedding(fast_tokens.time_range)
        future = self.future_tokens.weight.expand(batch, -1, -1)
        action = self.action_encoder(actions, timestep) + self.position_embedding.weight[:horizon]
        sequence = torch.cat((state, future, action), dim=1)
        mask = nn.functional.pad(fast_tokens.token_valid, (0, future.size(1) + horizon), value=True)
        hidden = self.model(sequence, timestep, context, mask)
        return self.action_decoder(hidden[:, -horizon:])

    def sample(
        self,
        context: TaskContext,
        fast_tokens: FastTokens,
        action_dim_mask: Tensor,
        noise: Tensor,
        num_steps: int,
    ) -> Tensor:
        if num_steps < 1:
            raise ValueError("num_steps must be positive")
        invalid = ~action_dim_mask[:, None, :]
        actions = noise.to(context.layer_features[0].dtype).masked_fill(invalid, 0)
        context = TaskContext(
            [None if x is None else x.float() for x in context.layer_features],
            context.attention_mask,
            context.time_condition,
        )
        dt = 1.0 / num_steps
        for step in range(num_steps):
            bucket = int(step / num_steps * 1000)
            timestep = torch.full((actions.size(0),), bucket, device=actions.device, dtype=torch.long)
            velocity = self._predict_velocity(context, actions, timestep, fast_tokens)
            actions = (actions + dt * velocity).masked_fill(invalid, 0)
        return actions
