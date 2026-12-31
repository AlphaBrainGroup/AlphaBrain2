# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from NVIDIA Isaac-GR00T for AlphaBrain 2.0 inference.
# Uses Diffusers (Hugging Face) under the Apache License 2.0.

import torch
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import TimestepEmbedding, Timesteps
from torch import nn

WIDTH = 1024
DEPTH = 16


class DenoiseTimeEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.time_proj = Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(256, WIDTH)

    def forward(self, timestep):
        return self.timestep_embedder(self.time_proj(timestep))


class TimeModulatedNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(WIDTH, WIDTH * 2)
        self.norm = nn.LayerNorm(WIDTH, elementwise_affine=False)

    def forward(self, hidden, condition):
        gain, bias = self.linear(nn.functional.silu(condition)).chunk(2, dim=-1)
        return self.norm(hidden) * (1 + gain[:, None]) + bias[:, None]


class DiTBlock(nn.Module):
    def __init__(self, cross_attention: bool):
        super().__init__()
        self.norm1 = TimeModulatedNorm()
        self.attn1 = Attention(
            query_dim=WIDTH,
            cross_attention_dim=WIDTH if cross_attention else None,
            heads=16,
            dim_head=64,
            bias=True,
        )
        self.norm3 = nn.LayerNorm(WIDTH, elementwise_affine=False)
        self.ff = FeedForward(WIDTH, activation_fn="gelu-approximate")

    def forward(self, hidden, condition, features, mask):
        update = self.attn1(
            self.norm1(hidden, condition), encoder_hidden_states=features, attention_mask=mask
        )
        hidden = hidden + update
        return self.ff(self.norm3(hidden)) + hidden


class DiT(nn.Module):
    def __init__(self):
        super().__init__()
        self.timestep_encoder = DenoiseTimeEmbedding()
        self.transformer_blocks = nn.ModuleList(DiTBlock(i % 2 == 0) for i in range(DEPTH))

    def forward(self, hidden: torch.Tensor, timestep: torch.Tensor, context, self_mask: torch.Tensor):
        condition = self.timestep_encoder(timestep) + context.time_condition
        for block, features in zip(self.transformer_blocks, context.layer_features, strict=True):
            mask = self_mask if features is None else context.attention_mask
            hidden = block(hidden, condition, features, mask)
        return hidden
