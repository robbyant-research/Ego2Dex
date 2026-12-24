"""Single-frame DexPilot using fingertip vectors, segment directions and contact planes."""

from __future__ import annotations

from dataclasses import dataclass

import nlopt
import numpy as np

from .geometry import RobotGeometry


@dataclass(frozen=True)
class SolverConfig:
    project_dist: float = 0.015
    weak_fraction: float = 0.2
    weak_weight: float = 4.0
    huber_delta: float = 0.01
    posture_weight: float = 2e-5
    direction_weight: float = 0.002
    maxeval: int = 180
    ftol_abs: float = 1e-10
    mean_error_gate_m: float = 0.020
    max_error_gate_m: float = 0.050
    collision_weight: float = 1000.0
    collision_margin_m: float = 0.001
    collision_iterations: int = 4


class StatelessRetargeter:
    def __init__(self, bundle, calibration):
        self.config = SolverConfig()
        self.calibration = calibration
        self.robot = RobotGeometry(bundle, calibration)
        self.robot.enable_collision()
        self.rotation = np.asarray(calibration["rotation"])
        self.wrist = np.asarray(calibration["scaled_wrist_offset_m"])
        self.robot.offsets[0] = self.wrist
        self.finger_scales = np.asarray(self.calibration["finger_scales"])
        fingers = self.robot.fingers
        pairs = [(j, i) for i in range(1, fingers) for j in range(i + 1, fingers + 1)]
        pairs.extend((0, i) for i in range(1, fingers + 1))
        origin, task = zip(*pairs)
        self.origin = np.array(origin) * 4
        self.task = np.array(task) * 4
        self.pair_count = self.robot.fingers * (self.robot.fingers - 1) // 2
        self.thumb_pairs = self.robot.fingers - 1
        self.pair_first, self.pair_second = zip(
            *[(j, i) for i in range(fingers - 2) for j in range(i + 1, fingers - 1)]
        )
        self.pair_first, self.pair_second = list(self.pair_first), list(self.pair_second)
        self.span = self.robot.limits[:, 1] - self.robot.limits[:, 0]
        self.seeds = [
            self.robot.home.copy(),
            self.robot.limits[:, 0] + 0.35 * self.span,
            self.robot.limits[:, 0] + 0.65 * self.span,
        ]

    def reference(self, human):
        h = np.asarray(human, np.float64)
        if h.shape != (21, 3) or not np.isfinite(h).all():
            raise ValueError("Expected finite canonical MANO21 (21,3)")
        if np.linalg.norm(h[0]) > 1e-5 or np.max(np.linalg.norm(h, axis=-1)) > 0.5:
            raise ValueError("Expected wrist-centered metre coordinates")
        h = h[: len(self.robot.points)]
        target = h @ self.rotation.T + self.wrist
        for f, scale in enumerate(self.finger_scales):
            b = 4 * f + 1
            base = self.wrist + self.calibration["palm_scale"] * (h[b] @ self.rotation.T)
            target[b : b + 4] = base + scale * ((h[b : b + 4] - h[b]) @ self.rotation.T)
        reference = target[self.task] - target[self.origin]
        human_distance = np.linalg.norm(h[self.task] - h[self.origin], axis=1)
        weights = np.ones(len(self.origin))
        weights[self.pair_count :] = len(self.origin)
        x = np.clip(1 - human_distance[: self.pair_count] / self.config.project_dist, 0, 1)
        gate = x * x * (3 - 2 * x)
        gate[self.thumb_pairs :] *= np.minimum(
            gate[: self.thumb_pairs][self.pair_first], gate[: self.thumb_pairs][self.pair_second]
        )
        reference[: self.pair_count] *= 1 - self.config.weak_fraction * gate[:, None]
        weights[: self.pair_count] += self.config.weak_weight * gate
        seg = self.robot.segments
        directions = target[seg[:, 1]] - target[seg[:, 0]]
        norms = np.linalg.norm(directions, axis=1)
        if np.any(norms < 1e-8):
            raise ValueError("Degenerate human bone direction")
        return dict(vectors=reference, weights=weights, directions=directions / norms[:, None])

    def objective(self, reference, direction_weight=None, collision_constraints=()):
        cfg, robot = self.config, self.robot
        lam = cfg.direction_weight if direction_weight is None else direction_weight
        k = len(self.origin)

        def evaluate(q, grad):
            p, j = robot.evaluate(q, bool(grad.size))
            v = p[self.task] - p[self.origin]
            error = v - reference["vectors"]
            distance = np.linalg.norm(error, axis=1)
            loss = np.where(
                distance < cfg.huber_delta,
                0.5 * distance**2 / cfg.huber_delta,
                distance - 0.5 * cfg.huber_delta,
            )
            dp = float(np.dot(reference["weights"], loss) / k)
            delta = (q - robot.home) / self.span
            prior = cfg.posture_weight * float(np.mean(delta**2))
            segments = robot.segments
            bones = p[segments[:, 1]] - p[segments[:, 0]]
            length = np.maximum(np.linalg.norm(bones, axis=1), 1e-10)
            u = bones / length[:, None]
            e = u - reference["directions"]
            direction = lam * 0.5 * float(np.mean(np.sum(e * e, axis=1)))
            collision, cg = (
                robot.collision_penalty(
                    q, collision_constraints, cfg.collision_margin_m, bool(grad.size)
                )
                if collision_constraints
                else (0.0, np.zeros(len(q)))
            )
            if grad.size:
                derivative = (
                    error
                    * (
                        np.minimum(distance / cfg.huber_delta, 1)
                        / np.maximum(distance, 1e-12)
                        * reference["weights"]
                        / k
                    )[:, None]
                )
                jv = j[self.task] - j[self.origin]
                grad[:] = np.einsum("ki,kid->d", derivative, jv)
                grad[:] += 2 * cfg.posture_weight * delta / self.span / len(q)
                if lam:
                    bone_grad = (
                        lam
                        * (e - u * np.sum(u * e, axis=1, keepdims=True))
                        / length[:, None]
                        / len(bones)
                    )
                    grad[:] += np.einsum(
                        "ki,kid->d", bone_grad, j[segments[:, 1]] - j[segments[:, 0]]
                    )
                grad[:] += cfg.collision_weight * cg
            return dp + prior + direction + cfg.collision_weight * collision

        return evaluate

    def _solve(self, objective, seed):
        opt = nlopt.opt(nlopt.LD_SLSQP, len(seed))
        opt.set_lower_bounds(self.robot.limits[:, 0])
        opt.set_upper_bounds(self.robot.limits[:, 1])
        opt.set_maxeval(self.config.maxeval)
        opt.set_ftol_abs(self.config.ftol_abs)
        best = [float("inf"), np.asarray(seed, float).copy()]

        def wrapped(q, grad):
            value = objective(q, grad)
            if np.isfinite(value) and value < best[0]:
                best[:] = [value, q.copy()]
            return value

        opt.set_min_objective(wrapped)
        try:
            q = opt.optimize(seed)
            converged = opt.last_optimize_result() in (1, 2, 3, 4)
        except (RuntimeError, ValueError, nlopt.RoundoffLimited, nlopt.ForcedStop):
            q, converged = best[1], False
        return np.clip(q, *self.robot.limits.T), converged

    def retarget(self, human):
        self.robot.reset_query_state()
        reference = self.reference(human)
        candidates = []
        for seed in self.seeds:
            q, converged = self._solve(self.objective(reference, 0.0), seed)
            q, refined = self._solve(self.objective(reference), q)
            converged = converged and refined
            for _ in range(self.config.collision_iterations):
                if self.robot.collisions(q)[0] == 0:
                    break
                planes = self.robot.collision_constraints(q, self.config.collision_margin_m)
                q, refined = self._solve(self.objective(reference, collision_constraints=planes), q)
                converged = converged and refined
            value = self.objective(reference)(q, np.empty(0))
            points, _ = self.robot.evaluate(q)
            errors = np.linalg.norm(
                points[self.task] - points[self.origin] - reference["vectors"], axis=1
            )
            count, _ = self.robot.collisions(q)
            geometric = (
                errors.mean() <= self.config.mean_error_gate_m
                and errors.max() <= self.config.max_error_gate_m
            )
            violation = (
                np.maximum(self.robot.limits[:, 0] - q, q - self.robot.limits[:, 1]).clip(0).max()
            )
            numerical = np.isfinite(q).all() and violation <= 1e-6 and converged
            valid = numerical and geometric and count == 0
            candidates.append(((not valid, not numerical, count, value), q))
            if valid:
                break
        return min(candidates, key=lambda candidate: candidate[0])[1]
