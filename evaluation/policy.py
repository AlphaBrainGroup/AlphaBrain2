"""AlphaBrain 2.0 policy for RoboScope Kit."""

import argparse
from collections import deque
from math import gcd

import numpy as np
import torch
from roboscope_kit import ActionChunk, Observation, Policy, PolicyCapabilities, run

from alphabrain import AlphaBrainPolicy

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def libero(observation):
    features = observation.features
    state = features["state.proprioception"]
    # RoboScope already rotates the camera images. Convert xyzw to axis-angle.
    w = np.clip(float(state[6]), -1.0, 1.0)
    den = np.sqrt(1 - w * w)
    rotation = np.zeros(3) if np.isclose(den, 0) else state[3:6] * (2 * np.arccos(w) / den)
    return {
        "images": {
            "agentview_image": features["images.primary"],
            "robot0_eye_in_hand_image": features["images.wrist"],
        },
        "state": np.concatenate((state[:3], rotation, state[7:9])),
        "instruction": features["language.instruction"],
    }


def bimanual(observation, twin):
    features = observation.features
    joints = features["state.joints"]
    result = {
        "images": {
            "cam_high": features["images.head"],
            "cam_left_wrist": features["images.left_wrist"],
            "cam_right_wrist": features["images.right_wrist"],
        },
        "state": joints,
        "instruction": features["language.instruction"],
    }
    if twin:
        poses = np.asarray(observation.metadata["state.ee_pose"], dtype=np.float32).reshape(2, 7)
        result["state_ee"] = np.column_stack((poses, joints[[6, 13]])).ravel()
    return result


def kitchen(observation):
    features = observation.features
    fields = (
        "base_position",
        "base_rotation",
        "end_effector_position_relative",
        "end_effector_rotation_relative",
        "gripper_qpos",
    )
    return {
        "images": {
            "robot0_agentview_left": features["images.agentview_left"][-1],
            "robot0_agentview_right": features["images.agentview_right"][-1],
            "robot0_eye_in_hand": features["images.wrist"][-1],
        },
        "state": np.concatenate([features[f"state.{field}"][-1] for field in fields]),
        "instruction": features["language.instruction"],
    }


class AlphaBrain(Policy):
    def __init__(self, seed=0):
        self.seed = seed
        self.slots = {}
        self.pending = {}

    def load(self, context):
        name = context.benchmark.name
        self.benchmark = "robocasa" if name == "robocasa365" else name
        self.is_libero = name == "libero"
        self.suite = context.benchmark.suite
        self.policy = AlphaBrainPolicy.from_pretrained(
            context.checkpoint_path, self.benchmark, seed=self.seed
        )
        if self.is_libero:
            # Request every observation; the worker otherwise skips intermediate frames.
            return PolicyCapabilities(
                policy_name="AlphaBrain 2.0",
                supported_benchmarks=(name,),
                supported_suites={name: LIBERO_SUITES},
                required_features=tuple(f.name for f in context.benchmark.features),
            )
        horizon = self.policy.model.config.execution_steps
        samples = self.policy.adapter.history.samples(horizon)
        return PolicyCapabilities(
            policy_name="AlphaBrain 2.0",
            supported_benchmarks=(name,),
            required_features=tuple(f.name for f in context.benchmark.features),
            max_batch_size={"robotwin": 16, "robodojo": 10, "robocasa365": 5}[name],
            coalesce_action_requests=True,
            supported_action_chunk_sizes=(horizon,),
            observation_strides={name: gcd(horizon, *samples)},
            step_observation_updates=(name,) if self.benchmark == "robodojo" else (),
        )

    def reset(self, context):
        self.end_episode(context.episode_id)
        slot = 0
        while slot in self.slots.values():
            slot += 1
        self.slots[context.episode_id] = slot
        if self.is_libero:
            seed = self.seed + 10000 * LIBERO_SUITES.index(self.suite)
            seed += 100 * int(context.task_id) + context.metadata["episode_index"]
            self.policy.reset(slot, seed=seed)
            self.pending[slot] = deque()

    def end_episode(self, episode_id):
        slot = self.slots.pop(episode_id, None)
        if slot is not None:
            self.pending.pop(slot, None)
            self.policy.reset(slot)

    def unload(self):
        self.slots.clear()
        self.pending.clear()
        self.policy = None

    def observe(self, observation):
        if self.is_libero:
            row = libero(observation)
        elif self.benchmark == "robocasa":
            row = kitchen(observation)
        else:
            row = bimanual(observation, self.benchmark == "robotwin")
        self.policy.update(row, self.slots[observation.episode_id], step=observation.step)

    def act(self, observation):
        return self.act_batch((observation,))[0]

    def act_batch(self, observations):
        slots = [self.slots[obs.episode_id] for obs in observations]
        for obs in observations:
            for frame in obs.metadata.get("history", ()):
                self.observe(Observation.from_dict(frame))
            self.observe(obs)
        if self.is_libero:
            for slot in slots:
                if not self.pending[slot]:
                    self.pending[slot].extend(self.policy.predict(env_id=slot))
            return tuple(ActionChunk(self.pending[slot].popleft()[None]) for slot in slots)
        actions = self.policy.predict_batch(slots)
        if self.benchmark == "robotwin":
            actions = actions[..., [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13]]
        elif self.benchmark == "robocasa":
            actions = actions[..., [5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3, 4]]
        return tuple(ActionChunk(np.ascontiguousarray(chunk)) for chunk in actions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(AlphaBrain(args.seed))
