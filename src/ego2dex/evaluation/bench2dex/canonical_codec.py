"""Convert full robot joints to absolute palm poses and hand joints."""

from __future__ import annotations
import numpy as np

from .kinematics import finite_array
from .robot_schema import SIDES, get_robot_profile, named_indices

LEFT_END, RIGHT_END = slice(0, 7), slice(7, 14)
LEFT_HAND, RIGHT_HAND = slice(14, 41), slice(41, 68)


def canonical_valid_mask(profile):
    profile = get_robot_profile(profile)
    mask = np.zeros(68, dtype=np.bool_)
    mask[:14] = True
    mask[14 : 14 + profile.native_dof] = True
    mask[41 : 41 + profile.native_dof] = True
    return mask


def validate_canonical(value, profile):
    profile = get_robot_profile(profile)
    array = finite_array(value, name="native27 canonical")
    if array.ndim < 1 or array.shape[-1] != 68:
        raise ValueError("Bench2Dex absolute native27 carrier must end in D68")
    for pose in (LEFT_END, RIGHT_END):
        quaternion = array[..., pose.start + 3 : pose.stop]
        if np.max(np.abs(np.linalg.norm(quaternion, axis=-1) - 1.0)) > 1e-3:
            raise ValueError("Canonical quaternion must be a unit xyzw quaternion")
    padding = ~canonical_valid_mask(profile)
    if (np.abs(array[..., padding]) > 1e-7).any():
        raise ValueError("Nonzero padding in the robot hand targets")
    return array


def encode_native_observation(qpos, joint_names, profile, kinematics):
    profile = get_robot_profile(profile)
    q = finite_array(qpos, name="full q")
    if q.shape[-1] != len(joint_names):
        raise ValueError("Full named q width mismatch")
    poses = kinematics.forward_named(q, joint_names)
    output = np.zeros(q.shape[:-1] + (68,), dtype=np.float32)
    output[..., :14] = poses.reshape(q.shape[:-1] + (14,))
    for side, hand in zip(SIDES, (LEFT_HAND, RIGHT_HAND)):
        output[..., hand.start : hand.start + profile.native_dof] = q[
            ..., list(named_indices(joint_names, profile.finger_joint_names[side]))
        ]
    return output, canonical_valid_mask(profile)


def decode_canonical_action(canonical, *, current_q, joint_names, profile, kinematics, controller):
    profile = get_robot_profile(profile)
    value = validate_canonical(canonical, profile)
    if value.shape != (68,):
        raise ValueError("Execute exactly one D68 action at each policy boundary")
    full = controller.servo_named(current_q, joint_names, value[:14])
    for side, hand in zip(SIDES, (LEFT_HAND, RIGHT_HAND)):
        indices = named_indices(joint_names, profile.finger_joint_names[side])
        full[list(indices)] = value[hand.start : hand.start + profile.native_dof]
    return kinematics.project_named(full, joint_names).astype(np.float32)
