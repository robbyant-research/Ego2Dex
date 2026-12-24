"""Fit fingertip directions and thumb-relative geometry within the seed error budgets."""

from dataclasses import dataclass
import numpy as np

from .constraints import minimize_feasible
from .ik_refiner import IKRefiner


@dataclass(frozen=True)
class GeometryConfig:
    tip_direction_weight: float = 1.0
    relative_position_weight: float = 1.0
    relative_direction_weight: float = 0.25
    maxeval: int = 240


class FingertipGeometryRefiner(IKRefiner):
    def objective(self, ref):
        base = super().objective(ref)
        cfg = GeometryConfig()
        ids, bases = self.tip_ids, self.tip_ids - 1
        h = ref["points"]
        target_direction = h[ids] - h[ids - 1]
        target_direction /= np.linalg.norm(target_direction, axis=1)[:, None]
        target_vector = h[ids[1:]] - h[ids[0]]
        gap = np.linalg.norm(target_vector, axis=1)
        epsilon = 0.003
        direction_weight = np.where(gap >= epsilon, np.minimum((gap / 0.02) ** 2, 1.0), 0.0)
        target_norm = np.sqrt(np.sum(target_vector**2, axis=1) + epsilon**2)
        angle_scale = 1 - np.cos(np.deg2rad(30))
        scale2 = self.config.position_scale_m**2

        def evaluate(q, gradient):
            value = base(q, gradient)
            p, j = self.robot.evaluate(q, bool(gradient.size))
            terminal = p[ids] - p[bases]
            length = np.maximum(np.linalg.norm(terminal, axis=1), 1e-10)
            direction = terminal / length[:, None]
            dot = np.sum(direction * target_direction, axis=1)
            loss_direction = cfg.tip_direction_weight * np.mean(1 - dot) / angle_scale
            if gradient.size:
                dp = (
                    -cfg.tip_direction_weight
                    * (target_direction - dot[:, None] * direction)
                    / length[:, None]
                    / len(ids)
                    / angle_scale
                )
                gradient[:] += np.einsum("fi,fid->d", dp, j[ids] - j[bases])
            vector = p[ids[1:]] - p[ids[0]]
            error = vector - target_vector
            loss_relative = (
                0.5 * cfg.relative_position_weight * np.mean(np.sum(error**2, axis=1)) / scale2
            )
            if gradient.size:
                gradient[:] += (
                    cfg.relative_position_weight
                    * np.einsum("fi,fid->d", error, j[ids[1:]] - j[ids[0]])
                    / len(vector)
                    / scale2
                )
            norm = np.sqrt(np.sum(vector**2, axis=1) + epsilon**2)
            cosine = np.sum(vector * target_vector, axis=1) / (norm * target_norm)
            loss_relative_direction = (
                cfg.relative_direction_weight
                * np.mean(direction_weight * (1 - cosine))
                / angle_scale
            )
            if gradient.size:
                dp = (
                    -cfg.relative_direction_weight
                    * direction_weight[:, None]
                    * (
                        target_vector / (norm * target_norm)[:, None]
                        - cosine[:, None] * vector / norm[:, None] ** 2
                    )
                    / len(vector)
                    / angle_scale
                )
                gradient[:] += np.einsum("fi,fid->d", dp, j[ids[1:]] - j[ids[0]])
            return float(value + loss_direction + loss_relative + loss_relative_direction)

        return evaluate

    def retarget(self, human, tip_seed, pairwise_seed, collision_seed):
        ref = self.reference(human)
        objective = self.objective(ref)
        size, constraint, feasible = self.budgets(ref, tip_seed)
        candidates = []
        for seed in (collision_seed, tip_seed, pairwise_seed):
            seed = np.clip(np.asarray(seed, float), *self.robot.limits.T)
            if feasible(seed):
                candidates.append((objective(seed, np.empty(0)), seed))
            q = minimize_feasible(
                objective,
                seed,
                self.robot.limits,
                size,
                constraint,
                feasible,
                GeometryConfig.maxeval,
            )
            if feasible(q):
                candidates.append((objective(q, np.empty(0)), q))
        if not candidates:
            raise RuntimeError("No joint pose satisfies the fingertip and aperture error budgets")
        return min(candidates, key=lambda item: item[0])[1]
