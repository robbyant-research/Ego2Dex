"""Evaluate one or more of the eleven DexJoCo tasks using the official simulator."""

import argparse
import gc
import hashlib
import json
from operator import attrgetter
from pathlib import Path
import random
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from ..client import PolicyClient
from .codec import decode_canonical_action, encode_native_observation


CONDITIONS = ("spatial", "spatial+dynamics", "spatial+appearance")
# Modified by native resets. Restore the constructor values before each trial.
MODEL_FIELDS = """body_pos body_quat body_mass body_inertia geom_pos geom_quat geom_size
geom_friction geom_rgba geom_group geom_matid cam_pos cam_quat light_pos light_dir
light_ambient light_diffuse light_specular mat_rgba tex_data dof_damping
dof_frictionloss jnt_stiffness actuator_gainprm actuator_biasprm
vis.headlight.ambient vis.headlight.diffuse vis.headlight.specular""".split()


def episode_seed(task, regime, seed, episode, policy_seed=None):
    # These domain strings and the sorted JSON encoding fix the published RNG streams.
    kind = "environment" if policy_seed is None else "policy"
    payload = dict(domain=f"egovla.dexjoco.{kind}_episode_seed.v1", task=task, regime=regime,
                   benchmark_seed=seed, episode_index=episode)
    if policy_seed is not None:
        payload["base_policy_seed"] = policy_seed
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).digest()
    if policy_seed is None:
        return int.from_bytes(digest[:4], "big")
    return int.from_bytes(digest[:8], "big") % (2**63)


def preserve_camera(env):
    # Consume the native preset draw, then retain the camera pose used in training.
    camera = env._front_camera_id
    pos, quat = env._model.cam_pos[camera].copy(), env._model.cam_quat[camera].copy()
    draw = env.randomize_camera

    def matched():
        draw()
        env._model.cam_pos[camera] = pos
        env._model.cam_quat[camera] = quat

    env.randomize_camera = matched


def blend(old, new, weight, valid):
    result = ((1 - weight) * old + weight * new).astype(np.float32)
    for start in (3, 10):
        if not valid[start]:
            continue
        sl = slice(start, start + 4)
        a = old[sl].astype(np.float64)
        b = new[sl].astype(np.float64)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        dot = float(a @ b)
        if dot < 0:
            dot, b = -dot, -b
        if dot > .9995:
            q = (1 - weight) * a + weight * b
        else:
            angle = np.arccos(np.clip(dot, -1., 1.))
            q = np.sin((1 - weight) * angle) * a + np.sin(weight * angle) * b
        result[sl] = q / np.linalg.norm(q)
    result[~valid] = 0
    return result


def run_episode(env, config, condition, seed, episode, client, policy_seed, max_steps):
    task = config["env_name"]
    bimanual = config["robot_type"] == "dual_arm"
    regime = "rand_full" if condition == "spatial+appearance" else "rand_obj"
    sim_seed = episode_seed(task, regime, seed, episode)
    policy_seed = episode_seed(task, regime, seed, episode, policy_seed)
    random.seed(sim_seed)
    np.random.seed(sim_seed)
    raw = env.unwrapped
    rng = getattr(raw, "random_state", getattr(raw, "_random", None))
    if hasattr(rng, "seed"):
        rng.seed(sim_seed)
    if task in ("bimanual_assembly", "pinch_tongs"):
        raw._success_started = False
        raw._success_counter = 0
    obs, _ = env.reset(seed=sim_seed)
    if task == "click_mouse":
        quat = Rotation.from_rotvec([-3.14156462, -.0000691584035, -.00140317984]).as_quat()
        alignment = np.r_[[-.44294, .0000013729, 1.517], quat[[3, 0, 1, 2]], np.zeros(16)].astype(np.float32)
        alignment[7 + 12] = .263
        for _ in range(30):
            obs, _, terminated, truncated, _ = env.step(alignment)
            if terminated or truncated:
                raise RuntimeError("Episode ended during click_mouse alignment")
    camera = "ego_right" if task == "click_mouse" else config["camera_mapping"]["base"]
    plan = {}
    hold = None
    success = False
    for tick in range(max_steps):
        state, valid = encode_native_observation(obs["state"][:46 if bimanual else 23])
        # The controller has a fixed three-tick delay and requests a new H32 plan every five ticks.
        if tick % 5 == 0:
            chunk = client.predict(obs[camera], state, valid, config["prompt"], benchmark="dexjoco",
                                   hand_type="allegro", seed=policy_seed if tick == 0 else None)
            anchor = tick
        if tick == anchor + 3:
            times = range(tick, anchor + len(chunk))
            overlap = sum(t in plan for t in times)
            for i, t in enumerate(times):
                new = np.where(valid, chunk[t - anchor], 0)
                plan[t] = blend(plan[t], new, (i + 1) / (overlap + 1), valid) if t in plan else new
        if tick in plan:
            command = plan.pop(tick)
            hold = None
        else:
            if hold is None:
                hold = state
            command = hold
        obs, _, terminated, truncated, info = env.step(decode_canonical_action(command, bimanual=bimanual))
        success |= bool(info.get("succeed", False))
        if terminated or truncated:
            break
    return dict(task=task, condition=condition, seed=seed, episode=episode, steps=tick + 1, success=success, smoke=max_steps < 1500)


def evaluate_seed(get_environment, config, condition, seed, client, args, output):
    appearance = condition == "spatial+appearance"
    kwargs = {"password": config["password"]} if "password" in config else {}
    env = get_environment(
        policy_mode=True, render_mode="rgb_array", randomize=appearance,
        randomize_dynamics=condition == "spatial+dynamics", seed=seed, **kwargs)
    try:
        raw = env.unwrapped
        if appearance:
            preserve_camera(raw)
        baseline = []
        for name in MODEL_FIELDS:
            try:
                field = attrgetter(name)(raw._model)
            except AttributeError:
                continue
            baseline.append((field, field.copy()))
        for episode in range(args.episodes):
            for field, original in baseline:
                field[...] = original
            row = run_episode(env, config, condition, seed, episode, client,
                              args.policy_seed, args.max_steps)
            print(json.dumps(row), file=output, flush=True)
            print(json.dumps(row), flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX","COUNT"),
                        help="Run tasks[index::count] with a zero-based index")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--output", type=Path, required=True, help="New episode-level JSONL file")
    args = parser.parse_args()
    if min(args.episodes, args.max_steps) < 1:
        parser.error("episodes and max-steps must be positive")
    root = args.sim_root.resolve()
    sys.path.insert(0, str(root / "dexjoco"))
    from dexjoco.tasks import CONFIG_MAPPING

    tasks = args.tasks or sorted(p.stem for p in (root / "configs/rand_obj").glob("*.yaml"))
    if not tasks:
        parser.error("No task configurations found under --sim-root")
    if args.shard:
        index, count = args.shard
        if not 0 <= index < count:
            parser.error("--shard requires 0 <= INDEX < COUNT")
        tasks = tasks[index::count]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    client = PolicyClient(args.url)
    with args.output.open("x") as output:
        for condition in args.conditions:
            group = "rand_full" if condition == "spatial+appearance" else "rand_obj"
            for task in tasks:
                config = yaml.safe_load((root / "configs" / group / (task + ".yaml")).read_text())
                for seed in args.seeds:
                    evaluate_seed(CONFIG_MAPPING[task]().get_environment, config, condition,
                                  seed, client, args, output)
                    # Release cyclic camera references before creating the next EGL context.
                    gc.collect()


if __name__ == "__main__":
    main()
