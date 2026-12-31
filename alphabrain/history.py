from dataclasses import dataclass


@dataclass(frozen=True)
class History:
    frames: int
    interval: int
    sparse_frames: int = 0
    sparse_interval: int = 1

    @property
    def window(self):
        return (self.frames - 1) * self.interval

    @property
    def span(self):
        return self.sparse_frames * self.sparse_interval

    def recent(self, step):
        return [max(0, step - i) for i in range(self.window, -1, -self.interval)]

    def sparse(self, step):
        return [t for t in range(step - self.span, step - self.window, self.sparse_interval) if t >= 0]

    def samples(self, horizon):
        """Control steps to retain in each execution window, including future sparse history."""
        offsets = range(0, self.window + 1, self.interval)
        sparse = range(self.span, self.window, -self.sparse_interval)
        return sorted({-i % horizon for i in (*offsets, *sparse)})
