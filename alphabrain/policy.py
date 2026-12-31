import warnings
from copy import copy
from dataclasses import dataclass, replace
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import torch

from .action_head import ACTION_DIM, HORIZON
from .adapters import Adapter
from .config import CONFIGS
from .model import AlphaBrain
from .vlm import Subtask


@dataclass
class Episode:
    adapter: Adapter
    generator: torch.Generator
    instruction: str = ""
    subtask: Subtask | None = None


class AlphaBrainPolicy:
    def __init__(self, model: AlphaBrain, adapter: Adapter, seed: int):
        self.model = model
        self.device = next(model.parameters()).device
        self.adapter = adapter
        self.seed = seed
        self.episodes: dict[int, Episode] = {}
        self.generations: dict[int, int] = {}
        self.action_mask = torch.as_tensor(adapter.action_mask, device=self.device)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        benchmark: str,
        *,
        device: str = "cuda",
        attention: str | None = None,
        seed: int = 0,
    ):
        if benchmark not in CONFIGS:
            raise ValueError(f"Expected one of {tuple(CONFIGS)}, got {benchmark!r}")
        path = Path(checkpoint).expanduser().resolve()
        config = CONFIGS[benchmark]
        if attention is None and config.attention == "flash_attention_2" and find_spec("flash_attn") is None:
            warnings.warn("FlashAttention 2 is unavailable. Using PyTorch SDPA.", stacklevel=2)
            attention = "sdpa"
        if attention is not None:
            config = replace(config, attention=attention)
        if not (path / "model.safetensors").is_file():
            raise FileNotFoundError(path / "model.safetensors")
        if not (path / "processor" / "config.json").is_file():
            raise FileNotFoundError(path / "processor" / "config.json")
        adapter = config.adapter(path)
        model = AlphaBrain(path, config, torch.device(device))
        return cls(model, adapter, seed)

    def reset(self, env_id: int | None = None, *, seed: int | None = None):
        if seed is not None and env_id is None:
            raise ValueError("Pass an environment ID when setting the episode seed")
        for key in list(self.episodes) if env_id is None else [env_id]:
            if self.episodes.pop(key, None) is not None:
                self.generations[key] = self.generations.get(key, 0) + 1
        if seed is not None:
            self._start(env_id, seed)

    def _start(self, env_id, seed):
        adapter = copy(self.adapter)
        adapter.reset()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        self.episodes[env_id] = Episode(adapter, generator)

    def update(self, observation: dict, env_id: int = 0, *, step: int | None = None):
        """Record one control step, including steps between predictions."""
        if env_id not in self.episodes:
            self._start(env_id, self.adapter.episode_seed(self.seed, self.generations.get(env_id, 0), env_id))
        episode = self.episodes[env_id]
        instruction = observation.get("instruction") or episode.instruction
        if not instruction.strip():
            raise ValueError("An episode requires a task instruction")
        episode.adapter.update(observation["images"], observation["state"], observation.get("state_ee"), step=step)
        if instruction != episode.instruction and self.adapter.subtask_refresh_calls:
            episode.subtask = Subtask(self.adapter.subtask_refresh_calls)
        episode.instruction = instruction

    def predict(self, observation: dict | None = None, *, env_id: int = 0, noise=None) -> np.ndarray:
        if observation is not None:
            self.update(observation, env_id)
        return self.predict_batch([env_id], noise=noise)[0]

    def predict_batch(self, env_ids: list[int], *, noise=None) -> np.ndarray:
        if not env_ids or len(set(env_ids)) != len(env_ids):
            raise ValueError("Pass one or more distinct environment IDs")
        if missing := set(env_ids) - self.episodes.keys():
            raise ValueError(f"Missing observations for environments {sorted(missing)}")
        episodes = [self.episodes[i] for i in env_ids]
        if self.adapter.subtask_refresh_calls and len(episodes) > 1:
            # Generation and its refresh schedule are independent per episode.
            return np.stack([
                self.predict(env_id=env_id, noise=None if noise is None else noise[i:i + 1])
                for i, env_id in enumerate(env_ids)
            ])
        rows = [ep.adapter.prepare(ep.instruction) for ep in episodes]
        contents, states, times, valid = zip(*rows)
        config = self.model.config
        if noise is None:
            noise = torch.stack(
                [
                    torch.randn(
                        (HORIZON, ACTION_DIM),
                        device=self.device,
                        generator=ep.generator,
                        dtype=config.projection_dtype,
                    )
                    for _ in range(config.candidates)
                    for ep in episodes
                ]
            )
        normalized = self.model(
            list(contents),
            torch.as_tensor(np.stack(states), device=self.device),
            torch.as_tensor(np.stack(times), device=self.device),
            torch.as_tensor(np.stack(valid), device=self.device),
            self.action_mask,
            torch.as_tensor(noise, device=self.device),
            subtask=episodes[0].subtask,
        )
        actions = self.adapter.decode(normalized.float().cpu().numpy())
        if not np.isfinite(actions).all():
            raise ValueError("Policy produced non-finite actions")
        return actions[:, : config.execution_steps]
