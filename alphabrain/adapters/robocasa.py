import numpy as np
from PIL import Image

from ..history import History
from .base import Adapter, bounded_image


class RoboCasa(Adapter):
    cameras = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
    state_dim, action_dim = 16, 12
    state_slots, action_slots = tuple(range(16)), tuple(range(12))
    fps = 20.0
    history = History(frames=4, interval=2, sparse_frames=11, sparse_interval=50)
    quaternion_slots = (3, 4, 5, 6, 10, 11, 12, 13)
    switches = (4, 11)
    clip = (-1.5, 1.5)

    def sparse_image(self, frame):
        return Image.fromarray(frame).resize((128, 128), Image.Resampling.BILINEAR)

    def normalize(self, values):
        states, valid = super().normalize(values)
        np.clip(states, *self.clip, out=states)
        quat = values[:, self.quaternion_slots]
        states[:, self.quaternion_slots] = np.where(np.isfinite(quat), quat, 0)
        return states, valid

    def sparse_indices(self):
        if self.step <= self.history.window:
            return []
        return [0, *(i for i in super().sparse_indices() if i > 0)]

    def visual_items(self, steps):
        items = [{"type": "image", "image": self.sparse[i], "own_size": True} for i in self.sparse_indices()]
        indices = [i - steps[0] for i in steps]
        total = indices[-1] + 1
        for camera in range(len(self.cameras)):
            for start, size in ((0, 256), (2, 384)):
                clip = [
                    bounded_image(self.frames[i][camera], 90_000).resize(
                        (size, size), Image.Resampling.BICUBIC
                    )
                    for i in steps[start : start + 2]
                ]
                meta = {
                    "fps": self.fps,
                    "total_num_frames": total,
                    "duration": total / self.fps,
                    "frames_indices": indices[start : start + 2],
                }
                items.append({"type": "video", "video": clip, "video_metadata": meta})
        return items

    def decode(self, normalized):
        commands = super().decode(normalized)
        np.clip(commands, -1, 1, out=commands)
        commands[..., self.switches] = np.where(normalized[..., self.switches] > 0, 1, -1)
        return commands
