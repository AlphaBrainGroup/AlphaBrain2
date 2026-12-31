import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import resize

from ..history import History

JOINTS = (0, 1, 2, 3, 4, 5, 16, 29, 30, 31, 32, 33, 34, 45)


def bounded_image(frame: np.ndarray, pixels: int) -> Image.Image:
    h, w = frame.shape[:2]
    if h * w < pixels:
        return Image.fromarray(frame)
    scale = math.sqrt((pixels - 1) / (h * w))
    size = [max(1, int(h * scale)), max(1, int(w * scale))]
    tensor = torch.from_numpy(frame).permute(2, 0, 1).contiguous()
    resized = resize(tensor, size, antialias=True)
    return Image.fromarray(resized.permute(1, 2, 0).numpy())


def bounds(stats, width):
    low, span = (np.asarray(stats[k], np.float32) for k in ("low", "span"))
    if low.shape != (width,) or span.shape != low.shape or not np.isfinite([low, span]).all() or (span < 0).any():
        raise ValueError(f"Invalid normalization for {width} channels")
    return low, span


class Adapter:
    subtask_refresh_calls = 0
    cameras = ("cam_high", "cam_left_wrist", "cam_right_wrist")
    state_slots = action_slots = JOINTS
    state_dim = action_dim = 14
    history: History
    fps: float

    def __init__(self, checkpoint: Path):
        stats = json.loads((checkpoint / "normalization.json").read_text())
        self.state_low, self.state_span = bounds(stats["state"], len(self.state_slots))
        self.action_low, self.action_span = bounds(stats["action"], len(self.action_slots))
        self.action_mask = np.zeros(80, dtype=bool)
        self.action_mask[list(self.action_slots)] = True
        self.reset()

    @staticmethod
    def episode_seed(seed: int, generation: int, env_id: int) -> int:
        return seed + env_id

    def reset(self):
        self.step = -1
        self.frames = {}
        self.states = {}
        self.sparse = {}

    def update(self, images: dict[str, np.ndarray], state: np.ndarray, state_ee: np.ndarray | None = None, *, step=None):
        state = np.asarray(state, dtype=np.float32)
        if state.shape != (self.state_dim,):
            raise ValueError(f"Expected {self.state_dim} state values, got {state.shape}")
        frames = tuple(np.array(images[key], copy=True, order="C") for key in self.cameras)
        for key, frame in zip(self.cameras, frames):
            if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[-1] != 3 or min(frame.shape) == 0:
                raise ValueError(f"{key} must be HWC RGB uint8")

        values = self.pack(state, state_ee)
        step = self.step + 1 if step is None else step
        if step <= self.step or (self.step < 0 and step != 0):
            raise ValueError("Observation steps must start at zero and increase")
        for i in tuple(self.frames):
            if 0 < i < step - self.history.window:
                del self.frames[i], self.states[i]
        if self.history.span:
            self.sparse[step] = self.sparse_image(frames[0])
            for i in range(max(1, self.step - self.history.span), step - self.history.span):
                self.sparse.pop(i, None)
        self.step = step
        self.states[step] = values.copy()
        self.frames[step] = frames

    def pack(self, state, state_ee):
        return state

    def normalize(self, values):
        valid = np.isfinite(values)
        active = valid & (self.state_span > 0)
        scaled = 2 * (values - self.state_low) / np.where(self.state_span > 0, self.state_span, 1) - 1
        packed = np.zeros((len(values), 80), np.float32)
        packed[:, self.state_slots] = np.where(active, scaled, 0)
        return packed, valid.any(axis=1)

    def sparse_indices(self):
        return self.history.sparse(self.step)

    def prepare(self, instruction: str):
        if self.step < 0:
            raise ValueError("Update the adapter before inference")
        steps = self.history.recent(self.step)
        items = self.visual_items(steps)
        items.append({"type": "text", "text": instruction.strip()})
        indices = self.state_indices(steps)
        states, valid = self.normalize(np.stack([self.states[i] for i in indices]))
        times = (np.asarray(indices, np.float32) - self.step) / self.fps
        return items, states, times, valid

    def state_indices(self, steps):
        return steps

    def decode(self, normalized: np.ndarray) -> np.ndarray:
        values = np.asarray(normalized, np.float32)[..., self.action_slots[: self.action_dim]]
        return (values + 1) * 0.5 * self.action_span[: self.action_dim] + self.action_low[: self.action_dim]
