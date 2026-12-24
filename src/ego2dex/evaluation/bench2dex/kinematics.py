"""Named-joint URDF forward kinematics and joint-limit projection."""

from __future__ import annotations

from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET

import numpy as np

from .robot_schema import SIDES, get_robot_profile, named_indices, resolve_urdf, sanitize_joint_name


def finite_array(value, *, name="array"):
    value = np.asarray(value, dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError(f"Nonfinite {name}")
    return value


def normalize_xyzw(value):
    value = finite_array(value, name="quaternion")
    if value.shape[-1:] != (4,):
        raise ValueError("Quaternion must be xyzw width4")
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    if (norm < 1e-12).any():
        raise ValueError("Zero quaternion")
    return value / norm


def xyzw_to_matrix(value):
    q = normalize_xyzw(value)
    x, y, z, w = (q[..., i] for i in range(4))
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))


def matrix_to_xyzw(rotation):
    r = finite_array(rotation, name="rotation")
    if r.shape[-2:] != (3, 3):
        raise ValueError("Rotation must be 3x3")
    # The eigenvector formulation is stable at pi. Use a consistent quaternion sign.
    xx, xy, xz = r[..., 0, 0], r[..., 0, 1], r[..., 0, 2]
    yx, yy, yz = r[..., 1, 0], r[..., 1, 1], r[..., 1, 2]
    zx, zy, zz = r[..., 2, 0], r[..., 2, 1], r[..., 2, 2]
    k = (
        np.stack(
            (
                xx - yy - zz,
                yx + xy,
                zx + xz,
                zy - yz,
                yx + xy,
                yy - xx - zz,
                zy + yz,
                xz - zx,
                zx + xz,
                zy + yz,
                zz - xx - yy,
                yx - xy,
                zy - yz,
                xz - zx,
                yx - xy,
                xx + yy + zz,
            ),
            -1,
        ).reshape(r.shape[:-2] + (4, 4))
        / 3
    )
    q = np.linalg.eigh(k)[1][..., :, 3]
    return normalize_xyzw(np.where(q[..., 3:4] < 0, -q, q))


def pose_to_transform(pose):
    pose = finite_array(pose, name="pose")
    if pose.shape[-1:] != (7,):
        raise ValueError("Pose must be xyz+xyzw width7")
    out = np.broadcast_to(np.eye(4), pose.shape[:-1] + (4, 4)).copy()
    out[..., :3, :3] = xyzw_to_matrix(pose[..., 3:])
    out[..., :3, 3] = pose[..., :3]
    return out


def transform_to_pose(transform):
    return np.concatenate((transform[..., :3, 3], matrix_to_xyzw(transform[..., :3, :3])), -1)


def axis_rotation(axis, angle):
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angle = np.asarray(angle)
    return (
        np.eye(3)
        + np.sin(angle)[..., None, None] * k
        + (1 - np.cos(angle))[..., None, None] * (k @ k)
    )


def _origin(node):
    out = np.eye(4)
    if node is None:
        return out
    xyz = np.fromstring(node.attrib.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(node.attrib.get("rpy", "0 0 0"), sep=" ")
    if xyz.shape != (3,) or rpy.shape != (3,):
        raise ValueError("Invalid URDF origin")
    out[:3, 3] = xyz
    out[:3, :3] = (
        axis_rotation(np.array([0.0, 0.0, 1.0]), rpy[2])
        @ axis_rotation(np.array([0.0, 1.0, 0.0]), rpy[1])
        @ axis_rotation(np.array([1.0, 0.0, 0.0]), rpy[0])
    )
    return out


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    origin: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


class URDFKinematics:
    """Fixed-base URDF tree with scalar movable joints."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.links = {x.attrib["name"] for x in root.findall("link")}
        self.joints = {}
        self.by_child = {}
        for node in root.findall("joint"):
            kind = node.attrib["type"]
            if (
                kind not in ("fixed", "revolute", "continuous", "prismatic")
                or node.find("mimic") is not None
            ):
                raise ValueError("Only independent scalar/fixed URDF joints are supported")
            axis_node = node.find("axis")
            axis = np.fromstring(
                "1 0 0" if axis_node is None else axis_node.attrib.get("xyz", "1 0 0"), sep=" "
            )
            if kind == "fixed":
                axis = np.array([1.0, 0.0, 0.0])
            if axis.shape != (3,) or np.linalg.norm(axis) < 1e-12:
                raise ValueError("Invalid URDF axis")
            axis = axis / np.linalg.norm(axis)
            limit = node.find("limit")
            lower, upper = (-math.pi, math.pi) if kind == "continuous" else (0.0, 0.0)
            if kind not in ("fixed", "continuous"):
                if limit is None:
                    raise ValueError(f"Missing URDF limit {node.attrib['name']}")
                lower, upper = float(limit.attrib["lower"]), float(limit.attrib["upper"])
            name = sanitize_joint_name(node.attrib["name"])
            joint = Joint(
                name,
                kind,
                node.find("parent").attrib["link"],
                node.find("child").attrib["link"],
                _origin(node.find("origin")),
                axis,
                lower,
                upper,
            )
            if name in self.joints or joint.child in self.by_child:
                raise ValueError("Duplicate URDF joint/child")
            self.joints[name] = joint
            self.by_child[joint.child] = joint
        roots = self.links - set(self.by_child)
        if len(roots) != 1:
            raise ValueError(f"URDF must have one fixed root, got {roots}")
        self.root = next(iter(roots))
        self.active_names = tuple(n for n, j in self.joints.items() if j.kind != "fixed")
        for link in self.links:
            self.chain(link)  # Validate disconnected/cyclic asset before use.

    def chain(self, frame):
        if frame not in self.links:
            raise ValueError(f"Missing EEF/link frame {frame}")
        result, seen = [], set()
        while frame != self.root:
            if frame in seen or frame not in self.by_child:
                raise ValueError("Disconnected/cyclic URDF")
            seen.add(frame)
            joint = self.by_child[frame]
            result.append(joint)
            frame = joint.parent
        return tuple(reversed(result))

    def forward(self, q, names, frame):
        q = finite_array(q, name="joint q")
        if q.ndim < 1 or q.shape[-1] != len(names):
            raise ValueError("Named q shape mismatch")
        positions = dict(zip(tuple(sanitize_joint_name(n) for n in names), range(len(names))))
        if len(positions) != len(names):
            raise ValueError("Duplicate named q")
        out = np.broadcast_to(np.eye(4), q.shape[:-1] + (4, 4)).copy()
        for joint in self.chain(frame):
            out = out @ joint.origin
            if joint.kind == "fixed":
                continue
            if joint.name not in positions:
                raise ValueError(f"Missing FK joint {joint.name}")
            angle = q[..., positions[joint.name]]
            motion = np.broadcast_to(np.eye(4), out.shape).copy()
            if joint.kind == "prismatic":
                motion[..., :3, 3] = angle[..., None] * joint.axis
            else:
                motion[..., :3, :3] = axis_rotation(joint.axis, angle)
            out = out @ motion
        return out


class Bench2DexKinematics:
    def __init__(self, profile, asset_root=None):
        self.profile = get_robot_profile(profile)
        path = resolve_urdf(self.profile, asset_root)
        self.tree = URDFKinematics(path)
        if set(self.tree.active_names) != set(
            sanitize_joint_name(x) for x in self.profile.full_joint_names
        ):
            raise ValueError("Full URDF joint population differs from robot profile")
        self.runtime_limits = {}
        for side in SIDES:
            chain_names = {
                j.name for j in self.tree.chain(self.profile.eef_frames[side]) if j.kind != "fixed"
            }
            if chain_names != set(
                sanitize_joint_name(x) for x in self.profile.arm_joint_names[side]
            ):
                raise ValueError(f"EEF frame does not include exactly the {side} arm chain")

    def _validate_names(self, names):
        names = tuple(str(x) for x in names)
        named_indices(names, self.profile.full_joint_names)
        if len(names) != len(self.profile.full_joint_names):
            raise ValueError("Unexpected full articulation joints")
        return names

    def forward_named(self, qpos, joint_names):
        names = self._validate_names(joint_names)
        return np.stack(
            [
                transform_to_pose(self.tree.forward(qpos, names, self.profile.eef_frames[s]))
                for s in SIDES
            ],
            axis=-2,
        )

    def set_runtime_joint_limits(self, joint_names, lower, upper):
        names = self._validate_names(joint_names)
        lower, upper = finite_array(lower), finite_array(upper)
        if lower.shape != (len(names),) or upper.shape != lower.shape or (lower > upper).any():
            raise ValueError("Invalid runtime hard joint limits")
        result = {}
        for i, name in enumerate(names):
            key = sanitize_joint_name(name)
            j = self.tree.joints[key]
            lo, hi = max(j.lower, lower[i]), min(j.upper, upper[i])
            if lo > hi:
                raise ValueError(f"Incompatible URDF/runtime hard limits {name}")
            result[key] = (lo, hi)
        self.runtime_limits = result

    def limits_named(self, joint_names):
        self._validate_names(joint_names)
        pairs = [
            self.runtime_limits.get(
                sanitize_joint_name(n),
                (
                    self.tree.joints[sanitize_joint_name(n)].lower,
                    self.tree.joints[sanitize_joint_name(n)].upper,
                ),
            )
            for n in joint_names
        ]
        return np.asarray(pairs, dtype=np.float64).T

    def project_named(self, qpos, joint_names):
        q = finite_array(qpos)
        lower, upper = self.limits_named(joint_names)
        if q.shape[-1] != len(joint_names):
            raise ValueError("Joint target width mismatch")
        return np.clip(q, lower, upper)
