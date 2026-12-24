"""Per-fingertip and aperture constraints for geometry refinement."""

import nlopt
import numpy as np


def error_budgets(robot, ids, ref, tip_seed, scale, tip_budget_m, gap_budget_m):
    target = ref["points"][ids]
    p, _ = robot.evaluate(tip_seed)
    human_gap = np.linalg.norm(ref["vectors"], axis=1)
    tip = np.linalg.norm(p[ids] - target, axis=1) + tip_budget_m
    gap = np.abs(np.linalg.norm(p[ids[0]] - p[ids[1:]], axis=1) - human_gap) + gap_budget_m
    size = len(ids) + 2 * (len(ids) - 1)

    def constraint(values, q, gradient):
        p, j = robot.evaluate(q, bool(gradient.size))
        e = p[ids] - target
        v = p[ids[0]] - p[ids[1:]]
        d = np.maximum(np.linalg.norm(v, axis=1), 1e-10)
        error = d - human_gap
        values[:] = np.r_[
            (np.sum(e * e, axis=1) - tip**2) / scale**2,
            (error - gap) / scale,
            (-error - gap) / scale,
        ]
        if gradient.size:
            dj = np.einsum("fi,fid->fd", v / d[:, None], j[ids[0]] - j[ids[1:]]) / scale
            gradient[:] = np.vstack((2 * np.einsum("fi,fid->fd", e, j[ids]) / scale**2, dj, -dj))

    def feasible(q):
        if not np.isfinite(q).all():
            return False
        if np.any(q < robot.limits[:, 0] - 1e-7) or np.any(q > robot.limits[:, 1] + 1e-7):
            return False
        # Actual metric errors, not only scaled SQP constraint tolerances.
        p, _ = robot.evaluate(q)
        te = np.linalg.norm(p[ids] - target, axis=1)
        ge = np.abs(np.linalg.norm(p[ids[0]] - p[ids[1:]], axis=1) - human_gap)
        return bool(np.all(te <= tip + 1e-6) and np.all(ge <= gap + 1e-6))

    return size, constraint, feasible


def minimize_feasible(objective, seed, limits, size, constraint, feasible, maxeval):
    opt = nlopt.opt(nlopt.LD_SLSQP, len(seed))
    lo, hi = limits.T
    opt.set_lower_bounds(lo)
    opt.set_upper_bounds(hi)
    opt.set_maxeval(maxeval)
    opt.set_ftol_abs(1e-9)
    opt.set_xtol_rel(1e-7)
    best = [float("inf"), seed.copy()]

    def wrapped(q, gradient):
        v = objective(q, gradient)
        if np.isfinite(v) and v < best[0] and feasible(q):
            best[:] = [v, q.copy()]
        return v

    opt.set_min_objective(wrapped)
    opt.add_inequality_mconstraint(constraint, np.full(size, 1e-6))
    try:
        trial = opt.optimize(seed)
    except (RuntimeError, ValueError, nlopt.RoundoffLimited, nlopt.ForcedStop):
        trial = best[1]
    if not feasible(trial):
        trial = best[1]
    return trial
