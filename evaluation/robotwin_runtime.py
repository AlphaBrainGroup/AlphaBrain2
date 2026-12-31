"""Attach end-effector poses and intermediate observations to RoboTwin requests."""

CHANGES = {
    '        "state": observation["joint_action"]["vector"],': (
        '        "state": observation["joint_action"]["vector"],\n'
        '        "poses": np.concatenate([observation["endpose"][side + "_endpose"] '
        'for side in ("left", "right")]),'
    ),
    "        if self.needs_inference(step):": """        if step == 0:
            self.history = []
        if self.needs_observation_refresh(step):""",
    '            result = self.client.request(\n                "act",\n                {': (
        '            payload = {'
    ),
    '                        "step": int(step),': (
        '                        "step": int(step),\n'
        '                        "metadata": {"state.ee_pose": example["poses"].astype(np.float32)},'
    ),
    '                },\n            )\n            actions = np.asarray(result["action_chunk"]["actions"], dtype=np.float32)': '''
                }
            if self.needs_inference(step):
                payload["observation"]["metadata"]["history"] = self.history
                result = self.client.request("act", payload)
                self.history = []
            else:
                from copy import deepcopy
                self.history.append(deepcopy(payload["observation"]))
        if self.needs_inference(step):
            actions = np.asarray(result["action_chunk"]["actions"], dtype=np.float32)''',
}
