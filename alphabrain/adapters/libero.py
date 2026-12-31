import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ..history import History
from .base import Adapter


class Libero(Adapter):
    cameras = ("agentview_image", "robot0_eye_in_hand_image")
    state_dim, action_dim = 8, 7
    state_slots = (7, 8, 9, 16)
    action_slots = (7, 8, 9, 10, 11, 12, 16)
    fps = 20
    history = History(frames=21, interval=1)
    image_offsets = (0, 4, 8, 12, 20)
    subtask_refresh_calls = 2

    def pack(self, state, state_ee):
        if not np.isfinite(state).all():
            raise ValueError("Expected finite LIBERO state values")
        return state

    def relative_time(self, times):
        return np.asarray(times, np.float32) / self.fps

    def prepare(self, instruction):
        if self.step < 0:
            raise ValueError("Update the adapter before inference")
        # Both histories are newest first. Repeat the initial observation at the boundary.
        image_times = [-min(self.step, offset) for offset in self.image_offsets]
        times = [-min(self.step, offset) for offset in range(0, 20, 2)]
        items = [
            {"type": "image", "image": Image.fromarray(frame)}
            for t in image_times for frame in self.frames[self.step + t]
        ]
        text = (
            instruction + "\nObservation history: images are grouped in pairs (external camera, wrist camera), "
            "from current to past. Pair times in control steps relative to now: "
            + ", ".join(map(str, image_times)) + "."
            "\nProprioceptive history times in control steps relative to now: "
            + ", ".join(map(str, times)) + "."
        )
        items.append({"type": "text", "text": text})
        x = np.stack([self.states[self.step + t] for t in times])
        state, valid = self.normalize(np.column_stack((x[:, :3], x[:, 6] - x[:, 7])))
        np.clip(state, -1.5, 1.5, out=state)
        rotation = Rotation.from_rotvec(x[:, 3:6]).as_matrix()
        state[:, 10:13], state[:, 13:16] = rotation[:, :, 0], rotation[:, :, 1]
        return items, state, self.relative_time(times), valid

    def decode(self, normalized):
        # Convert targets relative to the current pose into consecutive simulator deltas.
        actions = super().decode(normalized)
        positions = actions[..., :3].astype(np.float64)
        delta = np.diff(positions, axis=1, prepend=0.0)
        rotations = Rotation.from_rotvec(actions[..., 3:6].reshape(-1, 3)).as_matrix()
        rotations = rotations.reshape(*actions.shape[:2], 3, 3)
        rotations[:, 1:] = rotations[:, 1:] @ rotations[:, :-1].swapaxes(-1, -2)
        angles = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec()
        actions[..., :3] = np.clip(delta / 0.05, -1, 1)
        actions[..., 3:6] = np.clip(angles.reshape(positions.shape) / 0.5, -1, 1)
        actions[..., 6] = np.where(actions[..., 6] > 0, 1, -1)
        return actions
