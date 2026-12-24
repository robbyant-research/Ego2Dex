"""Single-frame fingertip IK with posture and collision constraints."""

from dataclasses import dataclass
import numpy as np
from .constraints import error_budgets, minimize_feasible
from .geometry import RobotGeometry


@dataclass(frozen=True)
class IKConfig:
    bone_weight: float = 0.2
    posture_weight: float = 0.001
    position_scale_m: float = 0.01
    bone_cone_deg: float = 20.0
    collision_margin_m: float = 0.0005
    maxeval: int = 120
    tip_budget_m: float = 0.002
    gap_budget_m: float = 0.002


class IKRefiner:
    def __init__(self, bundle, calibration, *, collision=True):
        self.config = IKConfig()
        self.robot = RobotGeometry(bundle, calibration)
        if collision:
            self.robot.enable_collision()
        self.rotation = np.array(calibration["rotation"])
        self.wrist = np.array(calibration["wrist_offset_m"])
        self.tip_ids = np.arange(4, len(self.robot.points), 4)
        self.span = np.diff(self.robot.limits, axis=1).ravel()

    def reference(self, human):
        h = np.asarray(human, float)
        if h.shape != (21, 3) or not np.isfinite(h).all():
            raise ValueError("Expected MANO FK21")
        p = h[: len(self.robot.points)] @ self.rotation.T + self.wrist
        seg = self.robot.segments
        b = p[seg[:, 1]] - p[seg[:, 0]]
        length = np.linalg.norm(b, axis=1)
        if (length < 1e-8).any():
            raise ValueError("Degenerate source bone")
        return dict(
            points=p,
            directions=b / length[:, None],
            vectors=p[self.tip_ids[0]] - p[self.tip_ids[1:]],
        )

    def objective(self, ref):
        cfg = self.config
        r = self.robot
        ids = self.tip_ids
        scale2 = cfg.position_scale_m**2
        cone = np.cos(np.deg2rad(cfg.bone_cone_deg))
        normal = (1 - np.cos(np.deg2rad(45))) ** 2

        def evaluate(q, gradient):
            p, j = r.evaluate(q, bool(gradient.size))
            e = p[ids] - ref["points"][ids]
            tip = 0.5 * np.mean(np.sum(e * e, axis=1)) / scale2
            g = np.einsum("fi,fid->d", e, j[ids]) / len(ids) / scale2 if gradient.size else None
            seg = r.segments
            b = p[seg[:, 1]] - p[seg[:, 0]]
            length = np.maximum(np.linalg.norm(b, axis=1), 1e-10)
            u = b / length[:, None]
            dot = np.sum(u * ref["directions"], axis=1)
            violation = np.maximum(cone - dot, 0)
            bone = cfg.bone_weight * np.mean(violation**2) / normal
            if gradient.size:
                dp = (
                    -2
                    * cfg.bone_weight
                    * violation[:, None]
                    * (ref["directions"] - dot[:, None] * u)
                    / length[:, None]
                    / len(b)
                    / normal
                )
                g += np.einsum("bi,bid->d", dp, j[seg[:, 1]] - j[seg[:, 0]])
            delta = (q - r.home) / self.span
            posture = cfg.posture_weight * np.mean(delta**2)
            if gradient.size:
                g += 2 * cfg.posture_weight * delta / self.span / len(q)
                gradient[:] = g
            return float(tip + bone + posture)

        return evaluate

    def budgets(self, ref, seed):
        cfg = self.config
        return error_budgets(
            self.robot,
            self.tip_ids,
            ref,
            seed,
            cfg.position_scale_m,
            cfg.tip_budget_m,
            cfg.gap_budget_m,
        )

    def collision_rank(self, q, objective):
        violation = np.maximum(self.robot.limits[:, 0] - q, q - self.robot.limits[:, 1]).max()
        self.robot.reset_query_state()
        count, depth = self.robot.collisions(q)
        unsafe = violation > 1e-7 or count > 0
        return (unsafe, depth if unsafe else 0.0, count if unsafe else 0, objective(q, np.empty(0)))

    def retarget(self, human, ik_seed, pairwise_seed):
        """Reduce self-collision while preserving fingertip and aperture error budgets."""
        self.robot.reset_query_state()
        ref = self.reference(human)
        base = self.objective(ref)
        size, constraints, _ = self.budgets(ref, ik_seed)
        cfg = self.config

        def feasible(q):
            residual = np.empty(size)
            constraints(residual, q, np.empty((0, len(q))))
            return residual.max(initial=0) <= 1e-5

        candidates = [(self.collision_rank(ik_seed, base), ik_seed)]
        seeds = [ik_seed]
        if feasible(pairwise_seed):
            seeds.append(pairwise_seed)
        for seed in seeds:
            q = np.asarray(seed, float).copy()
            for weight in (10.0, 100.0, 1000.0, 1000.0):
                self.robot.reset_query_state()
                planes = self.robot.collision_constraints(q, cfg.collision_margin_m)

                def objective(x, gradient):
                    value = base(x, gradient)
                    if planes:
                        penalty, derivative = self.robot.collision_penalty(
                            x, planes, cfg.collision_margin_m, bool(gradient.size)
                        )
                        value += weight * penalty / cfg.position_scale_m**2
                        if gradient.size:
                            gradient[:] += weight * derivative / cfg.position_scale_m**2
                    return value

                trial = minimize_feasible(
                    objective, q, self.robot.limits, size, constraints, feasible, cfg.maxeval
                )
                if feasible(trial):
                    q = trial
                    candidates.append((self.collision_rank(q, base), q))
                if not candidates[-1][0][0]:
                    break
        return min(candidates, key=lambda item: item[0])[1]
