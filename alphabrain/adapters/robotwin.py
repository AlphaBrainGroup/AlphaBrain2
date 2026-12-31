import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize

from ..history import History
from .base import JOINTS, Adapter

WORLD_TO_BASE = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
BASE_ORIGIN = np.array([-0.65, 0, 0], np.float32)


def view(frame, size=(224, 320)):
    chw = torch.from_numpy(frame).permute(2, 0, 1).contiguous()
    image = resize(chw, list(size), interpolation=InterpolationMode.BICUBIC, antialias=True)
    return Image.fromarray(image.permute(1, 2, 0).numpy())


def collage(frames):
    canvas = Image.new("RGB", (320, 352))
    canvas.paste(view(frames[0]))
    for i, wrist in enumerate(frames[1:]):
        canvas.paste(view(wrist, (120, 160)), (160 * i, 228))
    return canvas


class RoboTwin(Adapter):
    fps = 30.0
    history = History(frames=7, interval=4)
    state_slots = (*JOINTS, *range(7, 16), *range(36, 45))
    action_slots = (*JOINTS, *range(7, 13), *range(36, 42))

    def update(self, images, state, state_ee=None, *, step=None):
        if "cam_high" not in images:
            images = {**images, "cam_high": images["cam_head"]}
        super().update(images, state, state_ee, step=step)

    def pack(self, state, state_ee):
        poses = np.asarray(state_ee, np.float32)
        if poses.shape != (16,) or not np.isfinite(poses).all() or not np.isfinite(state).all():
            raise ValueError("Expected finite joints and two (xyz, wxyz, gripper) poses")
        poses = poses.reshape(2, 8)
        positions = poses[:, :3] @ WORLD_TO_BASE.T - BASE_ORIGIN
        quat = poses[:, [4, 5, 6, 3]]
        norms = np.linalg.norm(quat, axis=1, keepdims=True)
        if np.any(norms < 1e-6):
            raise ValueError("Expected nonzero end effector quaternions")
        rotations = WORLD_TO_BASE @ Rotation.from_quat(quat / norms).as_matrix()
        features = np.concatenate((positions, rotations[:, :, 0], rotations[:, :, 1]), axis=1)
        joints = state.copy()
        joints[[6, 13]] = np.clip(joints[[6, 13]], 0, 1)
        return np.concatenate((joints, features.ravel())).astype(np.float32)

    def state_indices(self, steps):
        return [0, *steps]

    def visual_items(self, steps):
        history = [collage(self.frames[i]) for i in steps[:-1]]
        return [
            {"type": "image", "image": collage(self.frames[0])},
            {
                "type": "video",
                "video": history,
                "video_metadata": {
                    "fps": self.fps,
                    "total_num_frames": steps[-2] + 1,
                    "frames_indices": steps[:-1],
                },
            },
            *({"type": "image", "image": view(frame)} for frame in self.frames[self.step]),
        ]
