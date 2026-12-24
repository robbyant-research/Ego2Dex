"""Simulator-side policy client. Requires NumPy and the standard library."""

import base64
import json
import urllib.error
import urllib.request

import numpy as np


class PolicyClient:
    def __init__(self, url="http://127.0.0.1:8000", timeout=600):
        self.url = url.rstrip("/") + "/predict"
        self.timeout = timeout
        self.rng_state = None

    @staticmethod
    def observation(rgb, state, valid, instruction, *, benchmark, hand_type, seed):
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected a uint8 RGB image [H,W,3]")
        return dict(
            benchmark=benchmark,
            hand_type=hand_type,
            instruction=instruction,
            state=np.asarray(state).tolist(),
            valid=np.asarray(valid, bool).tolist(),
            image=base64.b64encode(image.tobytes()).decode("ascii"),
            shape=image.shape,
            seed=seed,
        )

    def _request(self, rows):
        request = urllib.request.Request(
            self.url, data=json.dumps(rows).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Policy returned HTTP {exc.code}: {exc.read().decode()}") from exc
        actions = np.asarray(result["actions"], np.float32)
        if actions.shape != (len(rows), 32, 68) or not np.isfinite(actions).all():
            raise ValueError("Expected a finite batch of 32-step absolute action chunks")
        return actions, result.get("rng_state")

    def predict(self, rgb, state, valid, instruction, *, benchmark, hand_type, seed=None):
        row = self.observation(
            rgb, state, valid, instruction, benchmark=benchmark, hand_type=hand_type, seed=seed
        )
        row["rng_state"] = self.rng_state if seed is None else None
        actions, self.rng_state = self._request([row])
        return actions[0]

    def predict_bidex(self, rows):
        """Preserve the order of query-ready environments for the joint velocity gate."""
        return np.concatenate(
            [self._request(rows[start : start + 4])[0] for start in range(0, len(rows), 4)]
        )
