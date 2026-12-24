"""BiDex-100 absolute wrist and Sharpa commands. Disk and simulator are right-first."""

import numpy as np


# Right-multiplication changes EE axes to the training convention. The native
# EE origin and parent frame are preserved. Quaternions here use xyzw.
_AXIS_QUAT = {
    "franka": {
        "left": np.array([0.00028142845433279536, 0.0002814284543328493, 0.7073880976323648, -0.7068252407236983]),
        "right": np.array([0.00028142845433279536, 0.0002814284543328493, 0.7073880976323648, -0.7068252407236983]),
    },
    "astribot": {
        "left": np.array([0.0, -0.7071067811865475, 0.0, 0.7071067811865476]),
        "right": np.array([0.7071067811865476, 0.0, 0.7071067811865475, 0.0]),
    },
}

LOWER = np.array([-0.1745, -0.3491, -0.5236, -0.3491, 0.0, -0.17453293, -0.3491, 0.0, 0.0, -0.17453293, -0.3491, 0.0, 0.0, -0.17453293, -0.3491, 0.0, 0.0, 0.0, -0.17453293, -0.3491, 0.0, 0.0])
UPPER = np.array([1.9199, 0.3491, 1.3963, 0.3491, 1.7453, 1.5708, 0.3491, 1.7453, 1.3963, 1.5708, 0.3491, 1.7453, 1.3963, 1.5708, 0.3491, 1.7453, 1.3963, 0.2618, 1.5708, 0.3491, 1.7453, 1.3963])
FRANKA_LIMITS = (LOWER.copy(), UPPER)
FRANKA_LIMITS[0][[5, 9, 13, 18]] = -.174533


def _change_axes(pose, rotation, *, inverse=False):
    q = pose[..., 3:7]
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(~np.isfinite(norm)) or np.any(np.abs(norm - 1) > .01):
        raise ValueError("BiDex wrist quaternion must be unit xyzw")
    q = q / norm
    xyz = -rotation[:3] if inverse else rotation[:3]
    vector = q[..., 3:] * xyz + rotation[3] * q[..., :3] + np.cross(q[..., :3], xyz)
    scalar = q[..., 3:] * rotation[3] - (q[..., :3] * xyz).sum(axis=-1, keepdims=True)
    return np.concatenate((pose[..., :3], vector, scalar), axis=-1)


def native_to_canonical(eef14, dex44, robot_type, is_action=False):
    """Pack native EE xyzw and hand joints. Out-of-codec Astribot actions mask a whole hand."""
    ee, dex = np.asarray(eef14, np.float64), np.asarray(dex44, np.float64)
    axes = _AXIS_QUAT[robot_type]
    if ee.shape[-1:] != (14,) or dex.shape != (*ee.shape[:-1], 44):
        raise ValueError("Expected matching EEF14 and Sharpa44 arrays")
    if not np.isfinite(ee).all() or not np.isfinite(dex).all():
        raise ValueError("Non-finite BiDex state or action")
    canonical = np.zeros((*ee.shape[:-1], 68), np.float32)
    valid = np.zeros_like(canonical, dtype=bool)
    for side, i, j, k, l in (("left", 7, 0, 22, 14), ("right", 0, 7, 0, 41)):
        canonical[..., j:j + 7] = _change_axes(ee[..., i:i + 7], axes[side])
        valid[..., j:j + 7] = True
        hand = dex[..., k:k + 22]
        if is_action:
            limits = FRANKA_LIMITS if robot_type == "franka" else (-6.2831, 6.2831)
            hand = np.clip(hand, *limits)
            valid[..., l:l + 22] = np.all(
                (hand >= LOWER - 1e-6) & (hand <= UPPER + 1e-6), axis=-1, keepdims=True
            )
        else:
            valid[..., l:l + 22] = True
        canonical[..., l:l + 22] = hand
    return canonical, valid


def canonical_to_native(canonical, robot_type):
    x = np.asarray(canonical, np.float64)
    if x.shape[-1:] != (68,) or not np.isfinite(x).all():
        raise ValueError("Expected finite absolute actions of width 68")
    axes = _AXIS_QUAT[robot_type]
    right = _change_axes(x[..., 7:14], axes["right"], inverse=True)
    left = _change_axes(x[..., :7], axes["left"], inverse=True)
    return (np.concatenate((right, left), axis=-1).astype(np.float32),
            np.concatenate((x[..., 41:63], x[..., 14:36]), axis=-1).astype(np.float32))
