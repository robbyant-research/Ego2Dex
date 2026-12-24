"""Evaluate Ego2Dex using the upstream Bench2Dex scene runner and metrics."""

import argparse
from collections import deque
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import yaml

from .canonical_codec import encode_native_observation, decode_canonical_action
from .kinematics import Bench2DexKinematics
from .original_controller import OriginalControllerAdapter
from .robot_schema import TASKS, get_robot_profile

MODES = ("none", "cov_only", "inv_only", "inv_cov")
POLICY_CAMERA = "cam_overhead"


def stage(root, assets, folder):
    """Resolve the sibling asset paths used by the upstream scene/config files."""
    if (root.parent / "dex2bench_dataset").resolve() == assets:
        return root
    replica = folder / "Bench2Dex"
    (folder / "dex2bench_dataset").symlink_to(assets, target_is_directory=True)
    (folder / "Dex2Assets").symlink_to(assets, target_is_directory=True)
    for name in (
        "benchmark",
        "build",
        "collector",
        "configs",
        "robots",
        "scenes",
        "script",
        "success",
        "teleop",
        "utils",
    ):
        shutil.copytree(root / name, replica / name, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(root / "run_policy.py", replica / "run_policy.py")
    return replica


class Adapter:
    uses_raw_observation = True
    returns_action_chunks = True

    def __init__(self, args):
        self.args = args
        self.profile = get_robot_profile(TASKS[args.task])
        self.fk = Bench2DexKinematics(self.profile, args.assets)
        self.actions = deque()
        self.client = None
        if not args.smoke_hold:
            from ego2dex.evaluation.client import PolicyClient

            self.client = PolicyClient(args.policy_url)

    def reset_model(self, seed=None):
        self.actions.clear()
        self.controller = None
        self.model_queries = 0
        base = (
            200_000_000 if self.args.condition == "inv_cov" else 100_000_000
        ) + self.args.seed * 10_000_000
        episode = int(seed) - base - int(self.args.task[:2]) * 100_000 + 1
        identity = json.dumps(
            [42, self.args.task, self.args.condition, self.args.seed, episode],
            separators=(",", ":"),
        )
        self.seed = int(hashlib.sha256(identity.encode()).hexdigest()[:16], 16) & ((1 << 63) - 1)

    def get_action(self, obs):
        robot = self.robot
        names = list(robot.joint_names)
        live = robot.data.joint_pos[0].detach().cpu().numpy()
        if self.controller is None:
            from collector.state_reader import read_joint_limits

            limits = read_joint_limits(robot)["hard"]
            self.fk.set_runtime_joint_limits(names, *limits)
            self.controller = OriginalControllerAdapter(
                robot=robot, profile=self.profile, kinematics=self.fk, native_limits=limits
            )
        if not self.actions:
            state, valid = encode_native_observation(live, names, self.profile, self.fk)
            rgb = obs["observation"][POLICY_CAMERA]["rgb"]
            if not np.asarray(rgb).any():
                raise ValueError("Bench2Dex overhead camera returned an empty image")
            if self.args.smoke_hold:
                actions = np.repeat(state[None], 32, axis=0)
            else:
                actions = self.client.predict(
                    rgb,
                    state,
                    valid,
                    obs["language"],
                    benchmark="bench2dex",
                    hand_type=self.profile.hand_type,
                    seed=self.seed,
                )
                self.model_queries += 1
            if np.asarray(actions).shape != (32, 68):
                raise ValueError(f"Expected an H32 D68 policy response, got {np.shape(actions)}")
            self.seed = None
            self.actions.extend(actions[:16])
        target = decode_canonical_action(
            self.actions.popleft(),
            current_q=live,
            joint_names=names,
            profile=self.profile,
            kinematics=self.fk,
            controller=self.controller,
        )
        return target

    def close(self):
        pass


def cell(args):
    root = Path(args.root)
    spec = yaml.safe_load((root / "scenes" / (args.task + ".yaml")).read_text())
    if spec["metrics"]["terminal"]["dwell_time_s"] != 0.5:
        raise ValueError("Expected a 0.5 second terminal dwell")
    budget = math.ceil(spec["metrics"]["expert_time_step"] * 1.5 / 3)
    seed = (200_000_000 if args.condition == "inv_cov" else 100_000_000) + args.seed * 10_000_000
    cli = [
        "run_policy.py",
        "--task",
        str(root / "scenes" / (args.task + ".yaml")),
        "--headless",
        "--enable-rgb",
        "--policy-type",
        "REMOTE",
        "--policy-name",
        "Ego2Dex",
        "--no-active-dof",
        "--robot-key",
        get_robot_profile(TASKS[args.task]).robot_key,
        "--enable-generalization",
        "--generalization-profile",
        args.condition,
        "--seed",
        str(seed),
        "--inv-cov-seed",
        str(seed),
        "--task-seed-id",
        str(int(args.task[:2])),
        "--episode-steps",
        str(args.steps or budget),
        "--num-episodes",
        str(args.episodes),
        "--output-dir",
        args.cell_output,
        "--early-stop",
        "--device",
        "cuda:0",
    ]
    if args.condition != "inv_cov":
        anchors = Path(args.anchors) / args.task / "replay-generalization"
        if not anchors.is_dir():
            raise FileNotFoundError(anchors)
        cli.extend(["--anchor-dir", str(anchors)])
    experience = os.environ.get("BENCH2DEX_KIT_EXPERIENCE")
    if experience:
        cli.extend(["--experience", experience])
    renderer = os.environ.get("BENCH2DEX_RENDERER_GPU")
    if renderer is not None:
        cli.append(
            f"--kit_args=--/renderer/activeGpu={int(renderer)} --/physics/cudaDevice=0 --/renderer/multiGpu/enabled=false"
        )
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.argv = cli
    spec = importlib.util.spec_from_file_location("bench2dex_rollout", root / "run_policy.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    # The policy was trained on the overhead view. Build only that sensor on each reset.
    upstream._DEFAULT_INFERENCE_CAMERAS = {POLICY_CAMERA}
    adapter = Adapter(args)
    upstream._load_remote_policy = lambda unused: adapter
    original = upstream._build_remote_policy_obs

    def observe(frames, robot_art, **options):
        adapter.robot = robot_art
        return original(frames, robot_art, **options)

    upstream._build_remote_policy_obs = observe
    run_episode = upstream._run_episode

    def evaluate_episode(**kwargs):
        result = run_episode(**kwargs)
        if result is None or result.terminated_reason not in ("max_steps", "stable_success"):
            raise RuntimeError(f"Bench2Dex episode interrupted: {getattr(result, 'error', None)}")
        if result.dwell_time_s != 0.5 or not result.policy_query_count:
            raise RuntimeError("Episode did not use the stable-success metric and RGB controller")
        # Upstream counts low-level IK updates. Each learned chunk drives up to 16 updates.
        result.policy_query_count = adapter.model_queries
        if result.stable_success:
            result.policy_queries_to_stable_success = adapter.model_queries
        return result

    upstream._run_episode = evaluate_episode
    try:
        upstream.main()
    finally:
        upstream.simulation_app.close()


def compact_anchors(path, folder):
    import h5py

    data = json.loads(path.read_text())
    for task, rows in data["tasks"].items():
        if task not in TASKS:
            raise ValueError(f"Unknown Bench2Dex task in anchor file: {task!r}")
        directory = folder / task / "replay-generalization"
        directory.mkdir(parents=True)
        if len(rows) != 50:
            raise ValueError(f"{task} needs 50 anchors")
        for i, row in enumerate(rows):
            suffix = "" if i < 25 else "_1"
            if row["source_demo_id"] != i or row["variant"] != ("main" if i < 25 else "_1"):
                raise ValueError(f"Unexpected anchor at {task}/{i}")
            with h5py.File(directory / f"episode_{i:06d}{suffix}.hdf5", "x") as f:
                f["meta/scene_generalization_sample"] = json.dumps(row["generalization_sample"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Official Bench2Dex checkout")
    parser.add_argument(
        "--assets", required=True, help="Directory with URDF-Zoo, Objects, Robots_p and Background"
    )
    parser.add_argument(
        "--anchors", required=True, help="Official dataset/ or a compact 50-anchor JSON"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy-url", default="http://127.0.0.1:8000")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASKS), default=sorted(TASKS))
    parser.add_argument("--conditions", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument(
        "--steps", type=int, help="Override the official episode budget for a smoke run"
    )
    parser.add_argument(
        "--smoke-hold",
        action="store_true",
        help="Exercise cameras, FK, IK and simulator with a held measured target",
    )
    parser.add_argument("--shard", type=int, nargs=2, metavar=("INDEX", "COUNT"), default=(0, 1))
    parser.add_argument("--cell", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.cell:
        args.task, args.condition, seed, args.cell_output = args.cell
        args.seed = int(seed)
        return cell(args)
    index, count = args.shard
    if not (0 <= index < count and 1 <= args.episodes <= 50) or (
        args.steps is not None and args.steps < 1
    ):
        parser.error("Invalid shard, episodes or step budget")
    if args.smoke_hold and not args.steps:
        parser.error("--smoke-hold needs a bounded --steps")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ego2dex-bench-") as tmp:
        folder = Path(tmp)
        assets = Path(args.assets).resolve()
        root = stage(Path(args.root).resolve(), assets, folder)
        anchors = Path(args.anchors).resolve()
        if anchors.is_file():
            compact_anchors(anchors, folder / "anchors")
            anchors = folder / "anchors"
        elif (anchors / "dataset").is_dir():
            anchors = anchors / "dataset"
        env = dict(os.environ, DEX2BENCH_DATASET_ROOT=str(assets))
        for task, mode, seed in itertools.product(
            args.tasks[index::count], args.conditions, args.seeds
        ):
            directory = out / task / mode / f"seed{seed}"
            if directory.exists():
                raise FileExistsError(f"Choose a fresh output directory: {directory}")
            cmd = [
                sys.executable,
                "-m",
                __package__,
                "--root",
                str(root),
                "--assets",
                str(assets),
                "--anchors",
                str(anchors),
                "--output",
                str(out),
                "--policy-url",
                args.policy_url,
                "--episodes",
                str(args.episodes),
                "--cell",
                task,
                mode,
                str(seed),
                str(directory),
            ]
            if args.steps:
                cmd.extend(["--steps", str(args.steps)])
            if args.smoke_hold:
                cmd.append("--smoke-hold")
            subprocess.run(cmd, env=env, check=True)
            paths = list(directory.rglob("per_episode.jsonl"))
            if len(paths) != 1:
                raise RuntimeError(f"Expected one upstream episode result under {directory}")
            rows = [json.loads(s) for s in paths[0].read_text().splitlines()]
            if len(rows) != args.episodes:
                raise RuntimeError(f"Expected {args.episodes} rows from {directory}")
            with (out / f"episodes-{index:03d}.jsonl").open("a") as f:
                for row in rows:
                    print(
                        json.dumps(
                            dict(
                                task=task,
                                condition=mode,
                                seed=seed,
                                episode=int(row["episode_index"]) - 1,
                                success=bool(row["success"]),
                                smoke=bool(args.steps or args.smoke_hold),
                                model_queries=row["policy_query_count"],
                            )
                        ),
                        file=f,
                    )


if __name__ == "__main__":
    main()
