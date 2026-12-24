"""Evaluate Ego2Dex with the BiDex-100 leaderboard's environments, IK and scoring."""

import argparse
import copy
import hashlib
import json
from pathlib import Path
import queue
import sys

import numpy as np

from ..client import PolicyClient
from .codec import canonical_to_native, native_to_canonical


class InferenceError(BaseException):
    """Propagate model errors past the benchmark's zero-action fallback."""


class ChunkPolicy:
    def __init__(self, client, robot, seed):
        self.client = client
        self.robot = robot
        self.seed = seed
        self.slots = {}

    def reset_env(self, index):
        self.slots.pop(index, None)

    def start(self, index, episode_id):
        self.slots[index] = dict(episode=episode_id, tick=0, chunk=None)

    def query_due(self, index):
        return index in self.slots and self.slots[index]["tick"] % 32 == 0

    def __call__(self, observations, adapters):
        try:
            due = [i for i in range(len(observations)) if self.query_due(i)]
            if due:
                rows = []
                for i in due:
                    obs = observations[i]
                    local = np.asarray(adapters[i].obs_ee_to_policy_frame(obs["abs_end_effector"]))
                    native = local[[0, 1, 2, 4, 5, 6, 3, 7, 8, 9, 11, 12, 13, 10]]
                    state, valid = native_to_canonical(
                        native, obs["dex_joint_position"], self.robot
                    )
                    slot = self.slots[i]
                    data = json.dumps(
                        [self.seed, slot["episode"], slot["tick"] // 32], separators=(",", ":")
                    )
                    digest = hashlib.sha256(data.encode()).digest()
                    seed = int.from_bytes(digest[:8], "big") % (2**63)
                    rows.append(
                        self.client.observation(
                            obs["images"]["head"],
                            state,
                            valid,
                            obs["language"],
                            benchmark="bidex100",
                            hand_type="sharpa",
                            seed=seed,
                        )
                    )
                for i, chunk in zip(due, self.client.predict_bidex(rows)):
                    self.slots[i]["chunk"] = canonical_to_native(chunk, self.robot)
            arms = np.zeros((len(observations), 14), np.float32)
            hands = np.zeros((len(observations), 44), np.float32)
            for i, slot in self.slots.items():
                k = slot["tick"] % 32
                ee, joints = slot["chunk"]
                arms[i], hands[i] = ee[k], joints[k]
                slot["tick"] += 1
            # Native Franka IK expects wxyz, Astribot IK consumes native xyzw.
            if self.robot == "franka":
                arms = arms[:, [0, 1, 2, 6, 3, 4, 5, 7, 8, 9, 13, 10, 11, 12]]
            return arms, hands
        except Exception as exc:
            raise InferenceError("Ego2Dex policy query failed") from exc


def manager_class(original):
    class Manager(original):
        def _start_next_episode(self, index):
            obs = super()._start_next_episode(index)
            if obs is None:
                self.infer_batch_fn.reset_env(index)
            else:
                episode = (
                    f"{self.ctx['suite']}/{self.ctx['task']}/{self.ctx['domain']}"
                    f"/s{self._seed[index]}/ep{self._ep[index]}"
                )
                self.infer_batch_fn.start(index, episode)
            return obs

        def run(self):
            try:
                return super().run()
            except BaseException:
                for i in range(self.N):
                    self.stop[i] = True
                    self.action_event[i].set()
                for thread in self.threads:
                    thread.join(timeout=5)
                if self._render_thread is not None and self._render_thread.is_alive():
                    self._render_queue.put(None)
                    self._render_thread.join(timeout=5)
                for writer in getattr(self, "_writer", []):
                    if writer is not None:
                        writer.close()
                raise

    return Manager


def run_cell(
    driver, manager_cls, client, suite, task, robot, domain, seed, recording, args, output
):
    task_hash = driver.stable_task_hash(suite, task)
    ood = domain == "out_of_domain"
    init = None if ood else driver.load_collection_init_states(suite, task)
    if not ood and (init is None or not init.size):
        raise ValueError(f"Missing official ID initial states for {suite}/{task}")
    budget = driver.max_steps_for_task(suite, task)
    if args.max_steps:
        budget = min(budget, args.max_steps)
    rows = []
    # OOD has its own model/geometry per episode; ID shares the task's model.
    groups = (
        (
            range(start, min(start + args.envs, args.episodes))
            for start in range(0, args.episodes, args.envs)
        )
        if ood
        else [range(args.episodes)]
    )
    calibration = None
    for group in groups:
        definitions = []
        envs, adapters = [], []
        try:
            for ep in group if ood else [None]:
                item, _, offset = driver.load_task_for_domain(
                    suite, task, domain, seed, task_hash, episode=ep
                )
                definitions.append((item, offset))
            policy = ChunkPolicy(client, robot, args.policy_seed)
            for i in range(min(args.envs, len(group))):
                source = definitions[i if ood else 0][0]
                env_seed = driver.oodmod.episode_seed(suite, task, seed, group[i], "environment")
                env = driver.BiDexEnv(
                    copy.deepcopy(source), control_mode="joint", cameras=["head"], seed=env_seed
                )
                envs.append(env)
                adapter = driver.ControlAdapter("robot_ee", robot, env)
                if robot == "franka":
                    if calibration is None:
                        adapter.set_franka_task_tcoll(suite, task)
                        calibration = adapter._Tcoll
                    else:
                        adapter._Tcoll = calibration
                adapters.append(adapter)
            episodes = queue.Queue()
            for ep in group:
                episodes.put((seed, ep))

            def video_path(s, ep):
                directory = (
                    args.output.parent / (args.output.stem + "_videos") / domain / suite / task
                )
                directory.mkdir(parents=True, exist_ok=True)
                return str(directory / f"s{s}_ep{ep:03d}.mp4")

            context = dict(
                suite=suite,
                task=task,
                thash=task_hash,
                init_states=init,
                weights=driver.subtask_weights(definitions[0][0], robot, suite, task),
                max_steps=budget,
                control_mode="robot_ee",
                robot=robot,
                arm="dual",
                t_arm="dual",
                record_video=bool(recording),
                record_episodes=recording,
                mp4_path_fn=video_path,
                language="",
                rank=0,
                domain=domain,
                ood_offset=0.05 if any(o for _, o in definitions) else 0.0,
                settle_s=1.0,
                total_eps=len(group),
                heterogeneous_models=ood,
                episode_assignments=[(seed, ep) for ep in group] if ood else None,
            )
            for row in manager_cls(envs, adapters, policy, episodes, context).run():
                print(
                    json.dumps(
                        dict(
                            task=f"{suite}/{task}",
                            robot=robot,
                            domain=domain,
                            smoke=args.max_steps is not None,
                            **row,
                        )
                    ),
                    file=output,
                    flush=True,
                )
                rows.append(row)
        finally:
            for i, env in enumerate(envs):
                driver._close_eval_env(env, definitions[i if ood else 0][0])
    if {(row["seed"], row["ep"]) for row in rows} != {(seed, ep) for ep in range(args.episodes)}:
        raise RuntimeError("Incomplete native rollout")
    summary = driver.aggregate(rows)
    print(
        json.dumps(
            dict(task=f"{suite}/{task}", domain=domain, seed=seed, mean_rate=summary["mean_rate"])
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-root", type=Path, required=True)
    parser.add_argument(
        "--eval-h5", type=Path, help="Defaults to the official checkout's eval_dataset.h5"
    )
    parser.add_argument(
        "--shard",
        type=int,
        nargs=2,
        metavar=("INDEX", "COUNT"),
        help="Run tasks[index::count] with a zero-based index",
    )
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--tasks", nargs="+", help="Suite/task entries; default is all registered tasks"
    )
    parser.add_argument(
        "--domains",
        nargs="+",
        choices=["in_domain", "out_of_domain"],
        default=["in_domain", "out_of_domain"],
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="Defaults to 0,1 for ID and 2,3 for OOD"
    )
    parser.add_argument(
        "--envs", type=int, default=25, help="Concurrent native environments per worker"
    )
    parser.add_argument(
        "--record-episodes",
        type=int,
        default=2,
        help="Official full-length recording slots per task/domain",
    )
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument(
        "--episodes", type=int, default=25, help="Episodes per task, seed and domain"
    )
    parser.add_argument("--max-steps", type=int, help="Optional cap for a smoke rollout")
    parser.add_argument("--output", type=Path, required=True, help="New episode-level JSONL file")
    args = parser.parse_args()
    if (
        min(args.episodes, args.envs) < 1
        or args.record_episodes < 0
        or args.max_steps is not None
        and args.max_steps < 1
    ):
        parser.error("episodes and max-steps must be positive")
    sys.path.insert(0, str(args.sim_root.resolve()))
    from bidex.eval import run_leaderboard_eval as driver
    from bidex.eval.vector_rollout import VectorRolloutManager

    manager = manager_class(VectorRolloutManager)
    if args.eval_h5:
        driver._EVAL_H5_PATH = args.eval_h5.resolve()
    driver._eval_h5()
    catalog = {
        name: robot
        for suite in driver.BENCHMARKS
        for robot in ("franka", "astribot")
        for name in driver.enumerate_task_ids(suite, robot)
    }
    tasks = args.tasks or sorted(catalog)
    if not tasks or set(tasks) - catalog.keys():
        parser.error(f"Unknown or empty task selection: {set(tasks) - catalog.keys()}")
    client = PolicyClient(args.url)
    if args.shard:
        index, count = args.shard
        if not 0 <= index < count:
            parser.error("--shard requires 0 <= INDEX < COUNT")
        tasks = tasks[index::count]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        for task_id in tasks:
            suite, task = task_id.split("/")
            for domain in args.domains:
                seeds = args.seeds or ([0, 1] if domain == "in_domain" else [2, 3])
                recording = driver._build_record_episodes(
                    seeds, args.episodes, args.record_episodes
                )
                for seed in seeds:
                    run_cell(
                        driver,
                        manager,
                        client,
                        suite,
                        task,
                        catalog[task_id],
                        domain,
                        seed,
                        recording,
                        args,
                        output,
                    )


if __name__ == "__main__":
    main()
