"""Shared training and rollout transforms for absolute two-hand D68 observations."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize
from scipy.spatial.transform import Rotation

from ego2dex.evaluation.bench2dex.robot_schema import get_robot_profile
from ego2dex.evaluation.dexjoco.codec import ALLEGRO_SLOTS


def load_stats(benchmark, stats_dir=None):
    directory = (
        Path(stats_dir)
        if stats_dir is not None
        else Path(__file__).parent / "reference" / benchmark
    )
    return {
        "norm_stats": json.loads((directory / "physical.json").read_text())["norm_stats"],
        "hand_latent": json.loads((directory / "latent.json").read_text()),
    }


def _matrix(six):
    x = normalize(six[..., :3], dim=-1, eps=1e-8)
    z = normalize(torch.cross(x, six[..., 3:], dim=-1), dim=-1, eps=1e-8)
    return torch.stack((x, torch.cross(z, x, dim=-1), z), dim=-1)


def palm_basis(hand):
    """Rotation from the native Bench2Dex palm to the human training axes, xyzw."""
    if hand == "shadow":
        return (0.5, -0.5, 0.5, 0.5)
    return (np.sqrt(0.5), 0.0, np.sqrt(0.5), 0.0)


class PolicyTransform:
    def __init__(self, benchmark, hand_type, normalization=None, *, stats_dir=None):
        self.benchmark = benchmark
        if benchmark not in ("bench2dex", "bidex100", "dexjoco"):
            raise ValueError(f"Unknown benchmark: {benchmark}")
        self.profile = get_robot_profile(hand_type)
        self.source = (
            ALLEGRO_SLOTS if benchmark == "dexjoco" else np.arange(self.profile.native_dof)
        )
        self.slots = list(self.profile.faas_indices)
        self.stats = (load_stats(benchmark, stats_dir) if normalization is None else normalization)[
            "norm_stats"
        ]
        self.basis = palm_basis(hand_type) if benchmark == "bench2dex" else None
        self.axes = np.eye(3) if self.basis is None else Rotation.from_quat(self.basis).as_matrix()

    def _scale(self, key, x, inverse=False):
        table = self.stats[key]
        low, high = ("q01", "q99") if "q01" in table else ("min", "max")
        lo = np.asarray(table[low], np.float64)
        width = np.asarray(table[high], np.float64) - lo + 1e-6
        if inverse:
            return (x + 1) * 0.5 * width + lo
        value = (x - lo) / width * 2 - 1
        if self.benchmark == "dexjoco":
            value = np.clip(value, -1.5, 1.5)
        if self.benchmark == "bench2dex" and low == "min":
            value = np.clip(value, -1, 1)
        return value

    def _wrist(self, canonical, valid):
        pose = torch.as_tensor(canonical[..., :14], dtype=torch.float32).reshape(
            *canonical.shape[:-1], 2, 7
        )
        mask = np.broadcast_to(valid, canonical.shape)[..., :14].reshape(pose.shape).all(-1)
        quat = pose[..., 3:]
        if self.basis is not None:
            quat = normalize(quat, dim=-1, eps=1e-8)
            c = quat.new_tensor(self.basis)
            xyz = (
                quat[..., 3:] * c[:3]
                + c[3] * quat[..., :3]
                + torch.cross(quat[..., :3], c[:3].expand_as(quat[..., :3]), dim=-1)
            )
            w = quat[..., 3:] * c[3] - (quat[..., :3] * c[:3]).sum(dim=-1, keepdim=True)
            quat = normalize(torch.cat((xyz, w), dim=-1), dim=-1, eps=1e-8)
            quat = torch.where(quat[..., 3:] < 0, -quat, quat)
        x, y, z, w = normalize(quat, dim=-1, eps=1e-8).unbind(-1)
        six = torch.stack(
            (
                1 - 2 * (y * y + z * z),
                2 * (x * y + w * z),
                2 * (x * z - w * y),
                2 * (x * y - w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z + w * x),
            ),
            dim=-1,
        )
        return pose[..., :3], six, mask

    def prepare_state(self, canonical, valid):
        canonical, valid = np.asarray(canonical), np.asarray(valid, bool)
        pos, six, wrist_valid = self._wrist(canonical, valid)
        wrist = torch.cat((pos, six), dim=-1).reshape(18).numpy()
        wrist = self._scale("observation.state.end.position", wrist)
        native = canonical[14:].reshape(2, 27)
        native_valid = valid[14:].reshape(2, 27)
        if self.benchmark == "dexjoco":
            native = self._scale("observation.state.hand.position", native.ravel()).reshape(2, 27)
        q = np.zeros((2, 32), np.float32)
        qm = np.zeros((2, 32), bool)
        q[:, self.slots], qm[:, self.slots] = native[:, self.source], native_valid[:, self.source]
        q = q.ravel()
        if self.benchmark != "dexjoco":
            q = self._scale("observation.state.hand.position", q)
        mask = np.concatenate((np.repeat(wrist_valid, 9), qm.ravel()))
        return np.where(mask, np.concatenate((wrist, q)), 0).astype(np.float32), mask

    def labels(self, query, valid, targets, target_valid):
        targets, target_valid = np.asarray(targets), np.broadcast_to(target_valid, targets.shape)
        pos, six, state_ok = self._wrist(query, valid)
        target_pos, target_six, wr_ok = self._wrist(targets, target_valid)
        relative = []
        for side in range(2):
            inv = _matrix(six[side]).T
            local_pos = torch.einsum("ij,tj->ti", inv, target_pos[:, side] - pos[side])
            local_rot = torch.einsum("ij,tjk->tik", inv, _matrix(target_six[:, side]))
            local_six = local_rot[..., :2].transpose(-1, -2).flatten(-2)
            relative.append(torch.cat((local_pos, local_six), dim=-1))
        wrist = self._scale("action.end.position", torch.cat(relative, dim=-1).numpy())
        q = targets[..., 14:].reshape(-1, 2, 27)
        qm = target_valid[..., 14:].reshape(q.shape)
        dense = np.zeros_like(q)
        dense_mask = np.zeros(q.shape, bool)
        dense[..., : len(self.source)], dense_mask[..., : len(self.source)] = (
            q[..., self.source],
            qm[..., self.source],
        )
        wrist_valid = np.repeat(wr_ok & state_ok, 9, axis=-1)
        wrist = np.where(wrist_valid, wrist, 0).astype(np.float32)
        return wrist, wrist_valid, np.where(dense_mask, dense, 0), dense_mask

    def decode_actions(self, wrist, hand_qpos, canonical, valid):
        """Return absolute native wire poses anchored to the measured query state."""
        canonical, valid = np.asarray(canonical), np.asarray(valid, bool)
        state, _ = self.prepare_state(canonical, valid)
        anchor = self._scale("observation.state.end.position", state[:18], inverse=True).reshape(
            2, 9
        )
        rot = _matrix(torch.as_tensor(anchor[..., 3:], dtype=torch.float64)).numpy()
        wrist = self._scale("action.end.position", np.asarray(wrist), inverse=True).reshape(
            -1, 2, 9
        )
        pos = (rot @ wrist[..., :3, None])[..., 0] + anchor[..., :3]
        rotation = (
            rot
            @ _matrix(torch.as_tensor(wrist[..., 3:], dtype=torch.float64)).numpy()
            @ self.axes.T
        )
        for side in range(2):
            if not valid[side * 7]:
                rotation[:, side] = np.eye(3)
        quat = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat().reshape(len(wrist), 2, 4)
        q = np.zeros((len(wrist), 2, 27), np.float32)
        q[..., self.source] = np.asarray(hand_qpos).reshape(len(wrist), 2, -1)[
            ..., : len(self.source)
        ]
        out = np.concatenate(
            (np.concatenate((pos, quat), -1).reshape(-1, 14), q.reshape(-1, 54)), -1
        )
        return np.where(valid, out, 0).astype(np.float32)
