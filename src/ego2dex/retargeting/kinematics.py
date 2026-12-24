"""Differentiable forward kinematics for the bounded revolute joints in a URDF hand."""

from collections import defaultdict, deque
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation
import torch


class FingertipKinematics:
    def __init__(self, urdf, base_link, tip_links, joint_names, device):
        self.base = base_link
        self.tips = tip_links
        self.device = device
        self.count = len(joint_names)
        limits = np.zeros((self.count, 2))
        nodes = defaultdict(list)
        found = set()
        for joint in ElementTree.parse(urdf).findall("joint"):
            kind, name = joint.attrib["type"], joint.attrib["name"]
            if kind not in ("fixed", "revolute") or joint.find("mimic") is not None:
                raise ValueError(f"Unsupported joint {name} ({kind})")
            parent = joint.find("parent").attrib["link"]
            child = joint.find("child").attrib["link"]
            origin = joint.find("origin")
            pose = np.eye(4)
            if origin is not None:
                pose[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                pose[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            transform = torch.tensor(pose, dtype=torch.float32, device=device)
            index = None
            axis = None
            if kind == "revolute":
                index = joint_names.index(name)
                limit = joint.find("limit")
                limits[index] = float(limit.get("lower")), float(limit.get("upper"))
                xyz = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
                axis = torch.tensor(xyz, dtype=torch.float32, device=device)
                axis = axis / axis.norm()
                found.add(name)
            nodes[parent].append((parent, child, transform, index, axis))
        if found != set(joint_names):
            raise ValueError("Calibration joint names disagree with URDF")
        self.lower, self.upper = torch.tensor(limits.T, dtype=torch.float32, device=device)
        self.chain = []
        reachable = deque([base_link])
        while reachable:
            for edge in nodes[reachable.popleft()]:
                self.chain.append(edge)
                reachable.append(edge[1])
        if not set(tip_links) <= {edge[1] for edge in self.chain}:
            raise ValueError("Fingertips must descend from the calibrated wrist link")

    def angles(self, normalized):
        return (normalized + 1) * 0.5 * (self.upper - self.lower) + self.lower

    def __call__(self, radians):
        batch = len(radians)
        eye = torch.eye(4, device=self.device).expand(batch, 4, 4)
        poses = {self.base: eye}
        for parent, child, origin, index, axis in self.chain:
            pose = poses[parent] @ origin
            if index is not None:
                x, y, z = axis.unbind()
                zero = torch.zeros_like(x)
                skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero)).reshape(3, 3)
                angle = radians[:, index, None, None]
                cosine = angle.cos()
                rotation = (
                    cosine * eye[:, :3, :3]
                    + (1 - cosine) * torch.outer(axis, axis)
                    + angle.sin() * skew
                )
                motion = eye.clone()
                motion[:, :3, :3] = rotation
                pose = pose @ motion
            poses[child] = pose
        return torch.stack([poses[link][:, :3, 3] for link in self.tips], dim=1)
