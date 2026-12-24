"""Fit the shared physical and articulation statistics on all 800 official replays."""

import argparse
from collections import Counter
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from ego2dex.articulation import ArticulationVAE
from ego2dex.evaluation.bench2dex.canonical_codec import encode_native_observation
from ego2dex.evaluation.bench2dex.kinematics import Bench2DexKinematics, xyzw_to_matrix
from ego2dex.evaluation.bench2dex.robot_schema import TASKS
from .dataset import bench_episodes
from .transforms import palm_basis


def _rotation6(matrix):
    return matrix[..., :2].swapaxes(-1, -2).reshape(*matrix.shape[:-2], 6)


def _fit_pose(wire, hand):
    # Fit the histograms in FP64 after aligning the recorded FP32 quaternion.
    pose = wire[..., :14].reshape(-1, 2, 7)
    q = pose[..., 3:]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    c = np.asarray(palm_basis(hand), np.float32)
    xyz = q[..., 3:] * c[:3] + c[3] * q[..., :3] + np.cross(q[..., :3], c[:3])
    w = q[..., 3:] * c[3] - (q[..., :3] * c[:3]).sum(axis=-1, keepdims=True)
    quat = np.concatenate((xyz, w), axis=-1)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    return pose[..., :3], xyzw_to_matrix(quat)


class WristQuantiles:
    """First find the range on each axis, then accumulate a task-weighted histogram."""

    def __init__(self, shape, bins=4096):
        self.minimum = np.full(shape, np.inf)
        self.maximum = np.full(shape, -np.inf)
        self.bins = bins
        self.histogram = np.zeros((self.minimum.size, bins), np.float64)

    def observe(self, values, weight, pass_no):
        if pass_no == 0:
            self.minimum = np.minimum(self.minimum, values.min(axis=0))
            self.maximum = np.maximum(self.maximum, values.max(axis=0))
            return
        width = np.maximum(self.maximum - self.minimum, 1e-15)
        bins = ((values - self.minimum) / width * self.bins).astype(np.int64)
        bins = np.clip(bins, 0, self.bins - 1).reshape(len(values), -1)
        np.add.at(self.histogram, (np.arange(self.minimum.size), bins), weight)

    def quantiles(self):
        cumulative = self.histogram.cumsum(axis=1)
        result = {}
        for key, probability in (("q01", 0.01), ("q99", 0.99)):
            index = (cumulative >= cumulative[:, -1:] * probability).argmax(axis=1)
            midpoint = (index.reshape(self.minimum.shape) + 0.5) / self.bins
            result[key] = (self.minimum + midpoint * (self.maximum - self.minimum)).tolist()
        return result


def _trajectory(entry, fk):
    with h5py.File(entry.path, "r") as f:
        names = list(f["robot/joint_names"].asstr()[:])
        order = list(f["action/action_names"].asstr()[:])
        state = f["robot/qpos"][:]
        action = f["action/commanded"][:][:, [order.index(n) for n in names]]
        state = np.where((f["frame_valid"][:] & np.isfinite(state).all(1))[:, None], state, 0)
        action = np.where(
            (f["action/action_valid"][:] & np.isfinite(action).all(1))[:, None], action, state
        )
        action = fk.project_named(action, names)
        state, _ = encode_native_observation(state, names, entry.hand, fk)
        action, _ = encode_native_observation(action, names, entry.hand, fk)
    return entry, state, action


def fit(data_root, assets, vae_dir, output, device, *, tasks=None, count=50, batch=256):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "physical.json").exists() or (output / "latent.json").exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    entries = list(bench_episodes(data_root, tasks, count, True))
    sizes = Counter()
    geometry = {}
    trajectories = []
    for entry in entries:
        sizes[entry.task] += len(entry.anchors)
        if entry.hand not in geometry:
            geometry[entry.hand] = Bench2DexKinematics(entry.hand, assets)
        trajectories.append(_trajectory(entry, geometry[entry.hand]))
    if not sizes:
        raise ValueError("No complete H32 trajectories")
    state_w = WristQuantiles((18,))
    action_w = WristQuantiles((32, 18))
    hand_min = np.full((2, 32), np.inf)
    hand_max = np.full((2, 32), -np.inf)
    latent_sum = np.zeros(32)
    latent_square_sum = np.zeros(32)
    latent_mass = 0.0
    codec = ArticulationVAE.from_pretrained(vae_dir, device=device)
    for pass_no in range(2):
        for idx, (entry, state, actions) in enumerate(trajectories):
            profile = geometry[entry.hand].profile
            mass = 1 / (len(sizes) * sizes[entry.task])
            pos, rot = _fit_pose(state, entry.hand)
            goal, rotation = _fit_pose(actions, entry.hand)
            for start in range(0, len(entry.anchors), batch):
                anchor = entry.anchors[start : start + batch]
                future = anchor[:, None] + np.arange(32)
                wrist = np.concatenate((pos[anchor], _rotation6(rot[anchor])), -1).reshape(-1, 18)
                inv = rot[anchor, None].swapaxes(-1, -2)
                rel = np.concatenate(
                    (
                        (inv @ (goal[future] - pos[anchor, None])[..., None])[..., 0],
                        _rotation6(inv @ rotation[future]),
                    ),
                    -1,
                ).reshape(-1, 32, 18)
                state_w.observe(wrist, mass, pass_no)
                action_w.observe(rel, mass, pass_no)
            if pass_no == 0:
                slots = profile.faas_indices
                hand = state[entry.anchors, 14:].reshape(-1, 2, 27)[..., : profile.native_dof]
                hand_min[:, slots] = np.minimum(hand_min[:, slots], hand.min(axis=0))
                hand_max[:, slots] = np.maximum(hand_max[:, slots], hand.max(axis=0))
                counts = np.zeros(len(actions) + 1, np.int64)
                np.add.at(counts, entry.anchors, 1)
                np.add.at(counts, entry.anchors + 32, -1)
                weights = np.cumsum(counts[:-1]) * mass / (32 * 2)
                selected = np.flatnonzero(weights > 0)
                q = actions[:, 14:].reshape(-1, 2, 27)[..., : profile.native_dof]
                signs = np.array([profile.codec_signs[s] for s in ("left", "right")], np.float32)
                lower, upper = getattr(codec, entry.hand + "_limits").unbind(-1)
                for part in range(0, len(selected), batch):
                    rows = selected[part : part + batch]
                    v = torch.as_tensor(q[rows] * signs, device=device)
                    clipped = v.clamp(lower, upper)
                    if (v - clipped).abs().max() > 0.100001:
                        raise ValueError(
                            f"{entry.path}: joint target outside the calibrated codec range"
                        )
                    mu = codec.encode(entry.hand, clipped).cpu().numpy().astype(np.float64)
                    w = weights[rows, None, None]
                    latent_sum += (mu * w).sum(axis=(0, 1))
                    latent_square_sum += (mu**2 * w).sum(axis=(0, 1))
                    latent_mass += 2 * w.sum()
            if (idx + 1) % 25 == 0 or idx + 1 == len(trajectories):
                print(f"Pass {pass_no + 1}/2 episode {idx + 1}/{len(trajectories)}", flush=True)

    physical = {
        "observation.state.end.position": state_w.quantiles(),
        "action.end.position": action_w.quantiles(),
        "observation.state.hand.position": {
            "min": np.where(np.isfinite(hand_min), hand_min, 0).ravel().tolist(),
            "max": np.where(np.isfinite(hand_max), hand_max, 1).ravel().tolist(),
        },
    }
    mean = latent_sum / latent_mass
    std = np.sqrt(np.maximum(latent_square_sum / latent_mass - mean**2, 0))
    latent = {"mean": mean.tolist(), "scale": np.maximum(0.01, std).tolist()}
    for filename, data in (("physical.json", {"norm_stats": physical}), ("latent.json", latent)):
        temp = output / (filename + ".tmp")
        temp.write_text(json.dumps(data, separators=(",", ":")) + "\n")
        temp.replace(output / filename)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data-root", "assets", "vae-dir", "output"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--task", choices=sorted(TASKS), action="append", help="Subset for validating the fitter"
    )
    parser.add_argument("--episodes-per-task", type=int, default=50)
    args = parser.parse_args()
    fit(
        args.data_root,
        args.assets,
        args.vae_dir,
        args.output,
        args.device,
        tasks=args.task,
        count=args.episodes_per_task,
    )


if __name__ == "__main__":
    main()
