"""Thin adapters to Bench2Dex's original teleoperation controller.

The CLIK, restart, warm-start, output smoothing and limits are imported from
``teleop.arm_ik_controller``. This module only binds named joints and translates
our URDF-root palm poses to that controller's world-frame EE-body targets.
Pinocchio and the simulator are not imported at module import time.
"""

from __future__ import annotations

import copy

import numpy as np

from .kinematics import finite_array, pose_to_transform, transform_to_pose
from .robot_schema import SIDES


def shadow_eight_dof_config(original, native_limits, robot_names):
    """The declared Shadow exception; leave the imported configuration intact."""
    if native_limits is None:
        raise ValueError("native WRJ1 bounds required for Shadow 6+2")
    result = copy.deepcopy(original)
    result["num_joints"] = 8
    for side, prefix, palm in (("right", "", "palm"), ("left", "l_", "l_palm")):
        side_cfg = result[side]
        wrist = prefix + "WRJ1"
        if wrist not in side_cfg["joint_names"]:
            index = list(robot_names).index(wrist)
            side_cfg["joint_names"].append(wrist)
            side_cfg["joint_lower"].append(float(native_limits[0][index]))
            side_cfg["joint_upper"].append(float(native_limits[1][index]))
        side_cfg.update(ee_body=palm, pin_ee_frame=palm, pin_arm_q_indices="auto", ee_offset=None)
    result.pop("ee_offset", None)
    return result


def build_original_controllers(robot, robot_key, native_limits):
    """Instantiate the upstream class, including its measured-state calibration.

    Configuration replacement is scoped to construction: switching robots or
    repeating a Shadow episode cannot mutate the shared upstream registry.
    """
    import teleop.arm_ik_controller as original

    names = list(robot.joint_names)
    saved_shadow = original.ARM_JOINT_CONFIGS.get("ur5_shadow")
    controllers = {}
    if "shadow" in robot_key:
        original.ARM_JOINT_CONFIGS["ur5_shadow"] = shadow_eight_dof_config(
            saved_shadow, native_limits, names
        )
    try:
        for side in ("right", "left"):
            arm_type = original.detect_arm_type(names, side=side)
            if arm_type is None:
                raise ValueError(f"original detect_arm_type cannot resolve {robot_key}:{side}")
            ik = original.ArmIKController(arm_type, num_envs=1, device=robot.device, side=side)
            if ik._pin_model is None:
                raise ValueError(f"original URDF unavailable for {arm_type}:{side}")
            if (
                len(ik._pin_arm_q_idx) != len(ik.joint_names)
                or len(ik.joint_names) != ik.num_joints
            ):
                raise ValueError("original arm name/q-index mismatch")
            body_index = list(robot.body_names).index(ik.ee_body)
            indices = [names.index(name) for name in ik.joint_names]
            ik._calibrate_base_to_world(
                robot.data.joint_pos[0, indices].detach().cpu().numpy().astype(np.float64),
                robot.data.body_pos_w[0, body_index].detach().cpu().numpy().astype(np.float64),
                robot.data.body_quat_w[0, body_index].detach().cpu().numpy().astype(np.float64),
            )
            controllers[side] = (ik, indices, body_index)
    finally:
        if "shadow" in robot_key:
            original.ARM_JOINT_CONFIGS["ur5_shadow"] = saved_shadow
    return controllers


def fixed_frame_transform(tree, parent, child):
    """Require a fixed EE-to-palm relation instead of assuming equal axes."""
    if parent == child:
        return np.eye(4)
    chain = tree.chain(child)
    edges = []
    frame = child
    for joint in reversed(chain):
        if frame == parent:
            break
        edges.append(joint)
        frame = joint.parent
    if frame != parent or any(joint.kind != "fixed" for joint in edges):
        raise ValueError(f"{parent} -> {child} must be a fixed URDF transform")
    # Compose fixed origins directly. Inverting complete live FK would add
    # posture-dependent roundoff to this otherwise immutable contract field.
    transform = np.eye(4)
    for joint in reversed(edges):
        transform = transform @ joint.origin
    return transform


def palm_to_original_target(palm_pose_root, world_root, ee_to_palm, ee_offset):
    """Return the upstream tracking point and EE orientation (world wxyz).

    ``compute`` subtracts its EE offset itself. Adding it here exactly once
    makes its internal EE-body goal equal the physical palm goal converted via
    the full fixed transform. ARKit axis mappings do not apply to model poses.
    """
    world_ee = world_root @ pose_to_transform(palm_pose_root) @ np.linalg.inv(ee_to_palm)
    tracking_position = world_ee[:3, 3].copy()
    if ee_offset is not None:
        tracking_position += world_ee[:3, :3] @ np.asarray(ee_offset)
    xyzw = transform_to_pose(world_ee)[3:]
    return tracking_position, xyzw[[3, 0, 1, 2]]


class OriginalControllerAdapter:
    """Our palm representation with the original controller's solve algorithm."""

    def __init__(self, *, robot, profile, kinematics, native_limits):
        self.robot, self.profile, self.kinematics = robot, profile, kinematics
        self.names = tuple(robot.joint_names)
        self.controllers = build_original_controllers(robot, profile.robot_key, native_limits)
        tree = kinematics.tree
        self.reference_body = next(
            (
                name
                for name in robot.body_names
                if name in tree.links and all(joint.kind == "fixed" for joint in tree.chain(name))
            ),
            None,
        )
        if self.reference_body is None:
            raise ValueError("no fixed body can anchor the canonical URDF root to world")
        self.reference_index = list(robot.body_names).index(self.reference_body)
        self.ee_to_palm = {}
        for side, (ik, _, _) in self.controllers.items():
            if tuple(ik.joint_names) != tuple(profile.arm_joint_names[side]):
                raise ValueError(f"original controller arm names differ from profile: {side}")
            transform = fixed_frame_transform(tree, ik.ee_body, profile.eef_frames[side])
            self.ee_to_palm[side] = transform

    def _world_root(self, live):
        data, index = self.robot.data, self.reference_index
        position = data.body_pos_w[0, index].detach().cpu().numpy()
        wxyz = data.body_quat_w[0, index].detach().cpu().numpy()
        world_reference = pose_to_transform(np.r_[position, wxyz[[1, 2, 3, 0]]])
        root_reference = self.kinematics.tree.forward(live, self.names, self.reference_body)
        return world_reference @ np.linalg.inv(root_reference)

    def servo_named(self, current_q, joint_names, target):
        if tuple(joint_names) != self.names:
            raise ValueError("original controller runtime joint names changed")
        live = finite_array(current_q, name="measured q")
        poses = finite_array(target, name="palm goals").reshape(2, 7)
        full = live.copy()
        world_root = self._world_root(live)
        for side, pose in zip(SIDES, poses):
            ik, indices, body_index = self.controllers[side]
            position, wxyz = palm_to_original_target(
                pose, world_root, self.ee_to_palm[side], ik._ee_offset
            )
            output = ik.compute(
                target_pos=position,
                target_quat=wxyz,
                current_joint_pos=self.robot.data.joint_pos[:, indices],
                ee_pos_w=self.robot.data.body_pos_w[:, body_index],
                ee_quat_w=self.robot.data.body_quat_w[:, body_index],
                root_pos_w=self.robot.data.root_pos_w,
                root_quat_w=self.robot.data.root_quat_w,
            )
            solved = output[0].detach().cpu().numpy()
            if solved.shape != (len(indices),) or not np.isfinite(solved).all():
                raise ValueError(
                    f"original controller produced a nonfinite or malformed {side} target"
                )
            full[indices] = solved
        return full
