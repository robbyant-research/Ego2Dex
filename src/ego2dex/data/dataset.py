"""Read complete H32 trajectories directly from the three public datasets."""

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2.functional import resize

from ego2dex.evaluation.bench2dex.canonical_codec import encode_native_observation
from ego2dex.evaluation.bench2dex.kinematics import Bench2DexKinematics
from ego2dex.evaluation.bench2dex.robot_schema import TASKS
from ego2dex.evaluation.bidex100.codec import native_to_canonical
from ego2dex.evaluation.dexjoco.codec import (
    encode_native_observation as dex_state,
    encode_recorded_action,
)
from .transforms import PolicyTransform, load_stats

HORIZON = 32
RGB_STEPS = np.arange(0, HORIZON + 1, 4)
DEX_TASKS = (
    "bimanual_assembly",
    "bimanual_hanoi",
    "bimanual_microwave_cook",
    "bimanual_photograph",
    "bimanual_unlock_ipad",
    "click_mouse",
    "fold_glasses",
    "hammer_nail",
    "pick_bucket",
    "pinch_tongs",
    "water_plant",
)
BIDEX_COLUMNS = (
    "observation.states.abs_end_effector",
    "observation.states.dex_joint_position",
    "actions.abs_end_effector",
    "actions.dex_joint_position",
)


@dataclass
class Episode:
    task: str
    hand: str
    number: int
    instruction: str
    path: Path
    anchors: range | np.ndarray
    video: Path | None = None
    video_start: int = 0
    robot: str = ""
    tasks: dict | None = None


def _choose_root(root, child):
    path = Path(root).expanduser()
    return path / child if (path / child).is_dir() else path


def bench_episodes(root, tasks, count, replays):
    root = _choose_root(root, "dataset")
    for task in tasks or sorted(TASKS):
        for i in range(count if count is not None else 50):
            for suffix in ("", "_1") if replays else ("",):
                path = root / task / "replay-generalization" / f"episode_{i:06d}{suffix}.hdf5"
                with h5py.File(path, "r") as f:
                    steps = f["time/sim_step"][:]
                    stride = int(f["meta/step_stride"][()])
                    state_ok = np.isfinite(f["robot/qpos"][:]).all(1) & f["frame_valid"][:]
                    state_ok &= steps < f["meta/homing_start_sim_step"][()]
                    action_ok = (
                        np.isfinite(f["action/commanded"][:]).all(1) & f["action/action_valid"][:]
                    )
                    if len(steps) < 33:
                        continue

                    def complete(a, width):
                        return np.lib.stride_tricks.sliding_window_view(a, width).all(1)

                    valid = (
                        complete(state_ok, 33)
                        & complete(action_ok[:-1], 32)
                        & complete(np.diff(steps) == stride, 32)
                    )
                    if not np.isclose(float(f["meta/physics_dt"][()]) * stride, 1 / 20):
                        raise ValueError(f"{path}: expected 20 Hz replay")
                    anchors = np.flatnonzero(valid)
                    if len(anchors):
                        yield Episode(
                            task, TASKS[task], i, f["meta/instruction"].asstr()[()], path, anchors
                        )


def dex_episodes(root, tasks, count):
    root = _choose_root(root, "dexjoco_lerobot_datasets")
    for task in tasks or DEX_TASKS:
        leaf = root / task
        info = json.loads((leaf / "meta/info.json").read_text())
        choices = (
            ("observation.images.ego",)
            if task.startswith("bimanual_")
            else ("observation.images.front", "observation.images.ego_right")
        )
        (camera,) = [k for k in choices if k in info["features"]]
        prefix = "videos/" + camera
        texts = {
            row["task_index"]: row["__index_level_0__"]
            for row in pq.read_table(leaf / "meta/tasks.parquet").to_pylist()
        }
        columns = [
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            prefix + "/chunk_index",
            prefix + "/file_index",
            prefix + "/from_timestamp",
        ]
        for path in sorted((leaf / "meta/episodes").glob("*/*.parquet")):
            for row in pq.read_table(path, columns=columns).to_pylist():
                i, n = row["episode_index"], row["length"]
                if n <= HORIZON or (count is not None and i >= count):
                    continue
                data = info["data_path"].format(
                    chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
                )
                video = info["video_path"].format(
                    video_key=camera,
                    chunk_index=row[prefix + "/chunk_index"],
                    file_index=row[prefix + "/file_index"],
                )
                yield Episode(
                    task,
                    "allegro",
                    i,
                    row["tasks"][0],
                    leaf / data,
                    range(n - HORIZON),
                    leaf / video,
                    round(row[prefix + "/from_timestamp"] * info["fps"]),
                    tasks=texts,
                )


def bidex_episodes(root, tasks, count):
    root = _choose_root(_choose_root(root, "datasets"), "lerobotv21")
    for meta in sorted(root.glob("*/*/meta/info.json")):
        leaf = meta.parent.parent
        task = str(leaf.relative_to(root))
        if tasks and task not in tasks:
            continue
        info = json.loads(meta.read_text())
        texts = {
            row["task_index"]: row["task"]
            for row in map(json.loads, (leaf / "meta/tasks.jsonl").read_text().splitlines())
        }
        for line in (leaf / "meta/episodes.jsonl").read_text().splitlines():
            row = json.loads(line)
            i, n = row["episode_index"], row["length"]
            if n <= HORIZON or (count is not None and i >= count):
                continue
            fmt = dict(
                episode_index=i,
                episode_chunk=i // int(info.get("chunks_size", 1000)),
                video_key="observation.images.head_color",
            )
            yield Episode(
                task,
                "sharpa",
                i,
                row["tasks"][0],
                leaf / info["data_path"].format(**fmt),
                range(n - HORIZON),
                leaf / info["video_path"].format(**fmt),
                robot={"dual_fr3v2_sharpa": "franka", "astribot_s1_fixed_sharpa": "astribot"}[
                    row.get("robot_type", info["robot_type"])
                ],
                tasks=texts,
            )


@lru_cache(maxsize=4)
def _decoder(path):
    from torchcodec.decoders import VideoDecoder

    return VideoDecoder(str(path), device="cpu", dimension_order="NCHW", num_ffmpeg_threads=1)


@lru_cache(maxsize=4)
def _parquet(benchmark, path, episode):
    columns = ["observation.state", "action"] if benchmark == "dexjoco" else list(BIDEX_COLUMNS)
    columns += ["task_index", "frame_index"]
    table = pq.read_table(
        path, columns=columns, filters=[("episode_index", "=", episode)], use_threads=False
    )
    values = [np.asarray(table[name].to_pylist()) for name in columns]
    if not np.array_equal(values[-1], np.arange(len(table))):
        raise ValueError(f"Non-contiguous frames in {path}, episode {episode}")
    return values


class TrainingDataset(Dataset):
    def __init__(self, benchmark, episodes, assets, stats_dir, normalization=None):
        self.benchmark = benchmark
        self.episodes = list(episodes)
        if not self.episodes:
            raise ValueError(f"No complete {benchmark} episodes found under the supplied root")
        self.ends = np.cumsum([len(e.anchors) for e in self.episodes])
        self.task_groups = []
        start = 0
        for i, entry in enumerate(self.episodes):
            if i + 1 == len(self.episodes) or entry.task != self.episodes[i + 1].task:
                self.task_groups.append(range(start, int(self.ends[i])))
                start = int(self.ends[i])
        self.assets = assets
        self.normalization = (
            load_stats(benchmark, stats_dir) if normalization is None else normalization
        )
        self.transforms = {
            h: PolicyTransform(benchmark, h, self.normalization)
            for h in {e.hand for e in self.episodes}
        }
        self.fk = {}
        if benchmark == "bench2dex":
            if assets is None:
                raise ValueError(
                    "Bench2Dex requires --assets pointing to the upstream Assets directory with URDF-Zoo"
                )
            self.fk = {h: Bench2DexKinematics(h, asset_root=assets) for h in self.transforms}

    def __len__(self):
        return int(self.ends[-1])

    def window(self, index, *, images=True):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        i = bisect_right(self.ends, index)
        e = self.episodes[i]
        a = int(e.anchors[index - (self.ends[i - 1] if i else 0)])
        offsets = a + RGB_STEPS
        text = e.instruction
        if self.benchmark == "bench2dex":
            with h5py.File(e.path, "r") as f:
                names = list(f["robot/joint_names"].asstr()[:])
                order = list(f["action/action_names"].asstr()[:])
                fk = self.fk[e.hand]
                state, mask = encode_native_observation(f["robot/qpos"][a], names, e.hand, fk)
                command = f["action/commanded"][a : a + HORIZON][:, [order.index(v) for v in names]]
                projected = fk.project_named(command, names)
                actions, valid = encode_native_observation(projected, names, e.hand, fk)
                if images:
                    rgb = np.stack(
                        [
                            np.asarray(
                                Image.open(
                                    BytesIO(bytes(f["cameras/cam_overhead/rgb"][j]))
                                ).convert("RGB")
                            )
                            for j in offsets
                        ]
                    )
                    video = torch.from_numpy(rgb).permute(0, 3, 1, 2)
        else:
            arrays = _parquet(self.benchmark, e.path, e.number)
            text = e.tasks[int(arrays[-2][a])]
            if self.benchmark == "dexjoco":
                state, mask = dex_state(arrays[0][a])
                actions, valid = encode_recorded_action(arrays[1][a : a + HORIZON])
            else:
                state, mask = native_to_canonical(arrays[0][a], arrays[1][a], e.robot)
                actions, valid = native_to_canonical(
                    arrays[2][a : a + HORIZON], arrays[3][a : a + HORIZON], e.robot, is_action=True
                )
            if images:
                video = _decoder(e.video).get_frames_at((e.video_start + offsets).tolist()).data
        if images:
            video = resize(
                video, [256, 320], interpolation=InterpolationMode.BICUBIC, antialias=True
            )
        return e, text, state, mask, actions, valid, video if images else None

    def __getitem__(self, index):
        episode, text, state, mask, actions, valid, video = self.window(index)
        transform = self.transforms[episode.hand]
        faas, state_mask = transform.prepare_state(state, mask)
        values, action_mask, q, qmask = transform.labels(state, mask, actions, valid)
        return dict(
            instruction=text,
            video_pixels=video,
            faas_state=torch.from_numpy(faas),
            faas_state_valid_mask=torch.from_numpy(state_mask),
            actions=torch.from_numpy(values),
            action_valid_mask=torch.from_numpy(action_mask),
            raw_native_q=torch.from_numpy(q),
            raw_native_q_valid_mask=torch.from_numpy(qmask),
            hand_type_id=transform.profile.hand_type_id,
        )


def build_training_dataset(
    benchmark,
    data_root,
    processor=None,
    vae_dir=None,
    *,
    assets=None,
    stats_dir=None,
    normalization=None,
    tasks=None,
    episodes_per_task=None,
    include_replays=False,
):
    if benchmark == "bench2dex":
        episodes = bench_episodes(data_root, tasks, episodes_per_task, include_replays)
    elif benchmark == "dexjoco":
        episodes = dex_episodes(data_root, tasks, episodes_per_task)
    elif benchmark == "bidex100":
        episodes = bidex_episodes(data_root, tasks, episodes_per_task)
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return TrainingDataset(benchmark, episodes, assets, stats_dir, normalization)
