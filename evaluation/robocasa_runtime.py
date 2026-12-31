"""Deliver one control step at a time within each RoboCasa365 evaluation interval."""

import inspect
from pathlib import Path

from roboscope_kit.runtime.benchmarks.robocasa365 import worker

from alphabrain.config import CONFIGS


class Batch:
    def __init__(self, horizon, samples):
        self.horizon = horizon
        self.samples = samples
        self.step = 0
        self.history = []

    def advance(self, client, observations):
        from dataclasses import replace

        from roboscope_kit import ActionChunk

        offset = self.step % self.horizon
        if offset == 0:
            batch = []
            for slot, obs in enumerate(observations):
                history = [group[slot] for group in self.history]
                batch.append(replace(obs, step=self.step, metadata={"history": history}))
            self.actions = client.act_batch(tuple(batch))
            self.history.clear()
        elif offset in self.samples:
            group = []
            for obs in observations:
                values = {k: v if isinstance(v, str) else v[-1:] for k, v in obs.features.items()}
                group.append(dict(episode_id=obs.episode_id, step=self.step, features=values))
            self.history.append(group)
        self.step += 1
        return tuple(ActionChunk(chunk.actions[offset : offset + 1]) for chunk in self.actions)


def worker_source():
    config = CONFIGS["robocasa"]
    horizon = config.execution_steps
    samples = config.adapter.history.samples(horizon)
    code = Path(worker.__file__).read_text()
    boundary = "                if all(state.recent_success"
    changes = {
        "from __future__ import annotations": (
            f"from __future__ import annotations\n\n__package__ = {worker.__package__!r}"
        ),
        "def run_group(": inspect.getsource(Batch) + "\n\ndef run_group(",
        "reset_ids: list[str] = []": f"buffer = Batch({horizon}, {samples})\n        reset_ids: list[str] = []",
        "client.act_batch(observations)": "buffer.advance(client, observations)",
        "PolicyClient(args.policy_socket, timeout_s=300)": 'PolicyClient(args.policy_socket, timeout_s=300, encoding="msgpack")',
        "actions.shape != (ACTION_STEPS, ACTION_DIMENSION)": "actions.shape != (1, ACTION_DIMENSION)",
        "requires finite (8, 12)": "requires finite (1, 12)",
        boundary: (
            "                if max(s.steps for s in states) % ACTION_STEPS and not all(s.done for s in states):\n"
            "                    continue\n" + boundary
        ),
    }
    return code, changes


def launcher(python, worker_name):
    return f"""#!/usr/bin/env python3
import os
import sys
from pathlib import Path

root = Path(__file__).parent
command = [str(root / {python!r}), *sys.argv[1:]]
if command[1:3] == ["-m", {worker.__name__!r}]:
    command[1:3] = [str(root / {worker_name!r})]
os.execv(command[0], command)
"""
