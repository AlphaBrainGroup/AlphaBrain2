import hashlib

from ..history import History
from .base import Adapter, bounded_image


class RoboDojo(Adapter):
    fps = 25.0
    history = History(frames=4, interval=2, sparse_frames=16, sparse_interval=25)
    pixels = 65_537
    sparse_pixels = 16_385

    @staticmethod
    def episode_seed(seed: int, generation: int, env_id: int) -> int:
        key = f"{seed}:{generation}:{env_id}".encode()
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (2**63)

    def sparse_image(self, frame):
        return bounded_image(frame, self.sparse_pixels)

    def state_indices(self, steps):
        return [self.step]

    def visual_items(self, steps):
        items = []
        first = [bounded_image(self.frames[0][0], self.pixels)] if self.step else []
        sparse = [self.sparse[i] for i in self.sparse_indices()]
        for label, images, own_size in (("First frame:", first, False), ("Past frames:", sparse, True)):
            items.append({"type": "text", "text": label if images else label + " null"})
            for frame in images:
                items.append({"type": "image", "image": frame, "own_size": own_size})
            items.append({"type": "text", "text": "\n"})
        for camera in range(len(self.cameras)):
            clip = [bounded_image(self.frames[i][camera], self.pixels) for i in steps]
            items.append({"type": "video", "video": clip, "video_fps": self.fps / self.history.interval})
        return items
