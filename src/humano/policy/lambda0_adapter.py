"""Send HUMANO's SONIC/Dex3 observations to the local Lambda0 inference server."""

import json
import os
from urllib.request import Request, urlopen

import numpy as np

from humano.policy.server import (
    ACTION_HORIZON,
    STATE_PARTS,
    numpy_serialize,
    validate_action_chunk,
)


class Lambda0Policy:
    def __init__(self, url: str):
        self.endpoint = f"{url.rstrip('/')}/act"

    def predict(self, observation: dict) -> np.ndarray:
        state = observation["state"]
        # Lambda0 training uses the recorded 43 joints followed by projected gravity.
        proprio = np.concatenate(
            [state[name] for name, _ in STATE_PARTS] + [state["projected_gravity"]]
        )
        request = Request(
            self.endpoint,
            data=json.dumps(
                {
                    "image0": observation["image"]["ego_view"],
                    "language_instruction": observation["instruction"],
                    "proprio": proprio.tolist(),
                },
                default=numpy_serialize,
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=120) as response:
            action = np.asarray(json.load(response)["action"], dtype=np.float32)
        # The released checkpoint predicts 50 steps. HUMANO's wire contract uses 40.
        return validate_action_chunk(action[:ACTION_HORIZON])

    def reset(self) -> None:
        pass


def load_policy(checkpoint: str) -> Lambda0Policy:
    return Lambda0Policy(os.environ.get("LAMBDA0_URL", "http://127.0.0.1:22086"))
