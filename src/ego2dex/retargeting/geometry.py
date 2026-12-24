"""URDF task points, contact geometry and analytic point Jacobians."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pinocchio as pin


class RobotGeometry:
    def __init__(self, bundle, calibration):
        self.urdf = Path(bundle)
        if self.urdf.is_dir():
            self.urdf = self.urdf / (calibration["hand_id"] + ".urdf")
        self.model = pin.buildModelFromUrdf(str(self.urdf))
        self.data = self.model.createData()
        self._point_cache = None
        self.names = calibration["joint_names"]
        backend = [n for i, n in enumerate(self.model.names) if self.model.nqs[i]]
        self.order = np.array([backend.index(n) for n in self.names])
        self.limits = np.column_stack(
            (self.model.lowerPositionLimit, self.model.upperPositionLimit)
        )[self.order]
        self.home = np.clip(np.zeros(len(self.names)), *self.limits.T)
        self.points = calibration["points"]
        self.ids = np.array([self.model.getFrameId(p["link"], pin.BODY) for p in self.points])
        if np.any(self.ids >= self.model.nframes):
            raise ValueError("Unknown task link")
        self.fingers = len(self.points) // 4
        self.segments = np.array(
            [(i + j, i + j + 1) for i in range(1, len(self.points), 4) for j in range(3)]
        )
        self.offsets = np.array([p["offset"] for p in self.points], float)
        self.collision_model = None

    def backend_q(self, q):
        out = np.empty(self.model.nq)
        out[self.order] = q
        return out

    def evaluate(self, q, jacobian=False):
        cached = self._point_cache
        if (
            cached is not None
            and np.array_equal(q, cached[0])
            and (not jacobian or cached[2] is not None)
        ):
            return cached[1].copy(), cached[2].copy() if jacobian else None
        pinq = self.backend_q(q)
        if jacobian:
            pin.computeJointJacobians(self.model, self.data, pinq)
        else:
            pin.forwardKinematics(self.model, self.data, pinq)
        pin.updateFramePlacements(self.model, self.data)
        positions, jacobians = [], []
        for fid, offset in zip(self.ids, self.offsets):
            pose = self.data.oMf[int(fid)]
            delta = pose.rotation @ offset
            positions.append(pose.translation + delta)
            if jacobian:
                j = pin.getFrameJacobian(
                    self.model, self.data, int(fid), pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
                )
                # d(R offset)/dq = omega x (R offset).
                jacobians.append((j[:3] - pin.skew(delta) @ j[3:])[:, self.order])
        positions, jacobians = np.asarray(positions), np.asarray(jacobians) if jacobian else None
        self._point_cache = (
            np.array(q, copy=True),
            positions.copy(),
            jacobians.copy() if jacobian else None,
        )
        return positions, jacobians

    def enable_collision(self):
        self.collision_model = pin.buildGeomFromUrdf(
            self.model,
            str(self.urdf),
            pin.GeometryType.COLLISION,
            package_dirs=[str(self.urdf.parent)],
        )
        self.collision_model.addAllCollisionPairs()
        # Pinocchio exposes C++ references: erasing a vector entry invalidates
        # later pair wrappers. Save integer indices before removing adjacent pairs.
        pairs = [
            pin.CollisionPair(int(p.first), int(p.second))
            for p in self.collision_model.collisionPairs
        ]
        for pair in pairs:
            a = self.collision_model.geometryObjects[pair.first].parentJoint
            b = self.collision_model.geometryObjects[pair.second].parentJoint
            if a == b or self.model.parents[a] == b or self.model.parents[b] == a:
                self.collision_model.removeCollisionPair(pair)
        self.collision_data = pin.GeometryData(self.collision_model)
        for request in self.collision_data.collisionRequests:
            request.enable_contact = True
            request.num_max_contacts = 8
        for request in self.collision_data.distanceRequests:
            request.enable_nearest_points = True
            request.enable_signed_distance = True
        bounds = []
        for obj in self.collision_model.geometryObjects:
            obj.geometry.computeLocalAABB()
            bounds.append(
                (obj.geometry.aabb_local.min_.copy(), obj.geometry.aabb_local.max_.copy())
            )
        self.collision_centers = np.array([(lo + hi) / 2 for lo, hi in bounds])
        self.collision_extents = np.array([(hi - lo) / 2 for lo, hi in bounds])
        self.collision_indices = np.array(
            [(p.first, p.second) for p in self.collision_model.collisionPairs]
        )

    def collisions(self, q):
        """Return number of colliding pairs and the greatest penetration depth in metres."""
        self._point_cache = None
        pin.computeCollisions(
            self.model,
            self.data,
            self.collision_model,
            self.collision_data,
            self.backend_q(q),
            False,
        )
        count, max_depth = 0, 0.0
        for result in self.collision_data.collisionResults:
            if result.isCollision():
                count += 1
                for contact in result.getContacts():
                    max_depth = max(max_depth, abs(float(contact.penetration_depth)))
        return count, max_depth

    def reset_query_state(self):
        """Remove cross-frame FK and Coal cached GJK/support guesses.

        GeometryData requests/results carry warm-start state even when q itself
        is not warm-started. Keep the immutable models/meshes, recreate query
        data once per input frame to keep solutions independent of the previous frame.
        """
        self._point_cache = None
        self.data = self.model.createData()
        if self.collision_model is not None:
            self.collision_data = pin.GeometryData(self.collision_model)
            for request in self.collision_data.collisionRequests:
                request.enable_contact = True
                request.num_max_contacts = 8
            for request in self.collision_data.distanceRequests:
                request.enable_signed_distance = True

    def collision_constraints(self, q, margin=0.001):
        """Freeze contact planes for one smooth local subproblem.

        AABBs conservatively cull separated geometry; full collision QC remains
        independent. This avoids differentiating changing mesh contact features.
        """
        self.evaluate(q)
        pin.updateGeometryPlacements(
            self.model, self.data, self.collision_model, self.collision_data
        )
        rotations = np.array([p.rotation for p in self.collision_data.oMg])
        centers = np.einsum("nij,nj->ni", rotations, self.collision_centers) + np.array(
            [p.translation for p in self.collision_data.oMg]
        )
        extents = np.einsum("nij,nj->ni", np.abs(rotations), self.collision_extents)
        a, b = self.collision_indices.T
        nearby = np.flatnonzero(
            np.all(np.abs(centers[a] - centers[b]) <= extents[a] + extents[b] + margin, axis=1)
        )
        constraints = []
        for index in nearby:
            result = pin.computeDistance(self.collision_model, self.collision_data, int(index))
            distance = float(result.min_distance)
            normal = np.asarray(result.normal)
            nearest = (result.getNearestPoint1(), result.getNearestPoint2())
            # Coal mesh/mesh distance returns zero inside, with a zero normal.
            # Collision contacts supply local penetration normals in that case.
            if distance <= 1e-10:
                pin.computeCollision(self.collision_model, self.collision_data, int(index))
                contacts = self.collision_data.collisionResults[int(index)].getContacts()
                if contacts:
                    contact = max(contacts, key=lambda c: abs(c.penetration_depth))
                    distance = -abs(float(contact.penetration_depth))
                    normal = np.asarray(contact.normal)
                    nearest = (contact.getNearestPoint1(), contact.getNearestPoint2())
            if distance > margin or np.linalg.norm(normal) < 0.5:
                continue
            anchors = []
            for geometry_id, point in zip(self.collision_indices[index], nearest):
                fid = self.collision_model.geometryObjects[int(geometry_id)].parentFrame
                pose = self.data.oMf[fid]
                anchors.append((fid, pose.rotation.T @ (point - pose.translation)))
            offset = distance - normal @ (nearest[1] - nearest[0])
            constraints.append((anchors, normal.copy(), float(offset)))
        return constraints

    def collision_penalty(self, q, constraints, margin=0.001, jacobian=True):
        """Exact value/gradient for frozen local contact planes."""
        self.evaluate(q, jacobian)
        loss = 0.0
        grad = np.zeros(len(q))
        for anchors, normal, offset in constraints:
            points = []
            js = []
            for fid, local in anchors:
                pose = self.data.oMf[fid]
                delta = pose.rotation @ local
                points.append(pose.translation + delta)
                if jacobian:
                    j = pin.getFrameJacobian(
                        self.model, self.data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
                    )
                    js.append((j[:3] - pin.skew(delta) @ j[3:])[:, self.order])
            error = max(0.0, margin - offset - normal @ (points[1] - points[0]))
            loss += 0.5 * error**2
            if jacobian:
                grad -= error * (normal @ (js[1] - js[0]))
        return float(loss), grad
