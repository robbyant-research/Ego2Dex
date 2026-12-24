"""Convert DexJoCo world poses and Allegro joints to the shared absolute D68 layout."""

import numpy as np
from scipy.spatial.transform import Rotation


# Index, middle, ring, thumb in canonical Allegro order. The left simulator
# hand lists ring, middle, index, thumb. The permutation is its own inverse.
LEFT_FINGERS = np.array([8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15])
ALLEGRO_SLOTS = np.array([5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 0, 26, 2, 4])


def _encode(right_pose, right_q, left_pose=None, left_q=None):
    shape = right_pose.shape[:-1]
    canonical = np.zeros((*shape, 68), np.float32)
    valid = np.zeros(68, bool)
    canonical[..., 7:14] = right_pose
    canonical[..., 41 + ALLEGRO_SLOTS] = right_q
    valid[7:14] = valid[41 + ALLEGRO_SLOTS] = True
    if left_pose is not None:
        canonical[..., :7] = left_pose
        canonical[..., 14 + ALLEGRO_SLOTS] = left_q[..., LEFT_FINGERS]
        valid[:7] = valid[14 + ALLEGRO_SLOTS] = True
    return canonical, valid


def encode_native_observation(native):
    """Accept the 23/46 proprioceptive values, excluding environment task state."""
    x = np.asarray(native)
    if x.ndim == 0 or x.shape[-1] not in (23, 46) or not np.isfinite(x).all():
        raise ValueError("Expected finite DexJoCo proprioception of width 23 or 46")
    indices = [0, 1, 2, 4, 5, 6, 3]  # native wxyz to policy xyzw
    if x.shape[-1] == 23:
        return _encode(x[..., indices], x[..., 7:23])
    return _encode(x[..., indices], x[..., 14:30], x[..., 7:14][..., indices], x[..., 30:46])


def encode_recorded_action(native):
    """Training records use right-first blocks of xyz, rotation vector and 16 joints."""
    x = np.asarray(native)
    if x.ndim == 0 or x.shape[-1] not in (22, 44) or not np.isfinite(x).all():
        raise ValueError("Expected finite DexJoCo recorded actions of width 22 or 44")

    def pose(block):
        quat = Rotation.from_rotvec(block[..., 3:6].reshape(-1, 3)).as_quat()
        return np.concatenate((block[..., :3], quat.reshape(*block.shape[:-1], 4)), axis=-1)

    if x.shape[-1] == 22:
        return _encode(pose(x), x[..., 6:22])
    return _encode(pose(x), x[..., 6:22], pose(x[..., 22:44]), x[..., 28:44])


def decode_canonical_action(canonical, *, bimanual):
    """Return a 23/46-D command for DexJoCo's policy-mode wrapper."""
    x = np.asarray(canonical)
    if x.ndim == 0 or x.shape[-1] != 68 or not np.isfinite(x).all():
        raise ValueError("Expected finite absolute actions of width 68")

    def pose(start):
        q = x[..., start + np.array([6, 3, 4, 5])]
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("Invalid wrist quaternion")
        return np.concatenate((x[..., start:start + 3], q / norm), axis=-1)

    right = x[..., 41 + ALLEGRO_SLOTS]
    if bimanual:
        left = x[..., 14 + ALLEGRO_SLOTS][..., LEFT_FINGERS]
        return np.concatenate((pose(7), pose(0), right, left), axis=-1)
    return np.concatenate((pose(7), right), axis=-1)
