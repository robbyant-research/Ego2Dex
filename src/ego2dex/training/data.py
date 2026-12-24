"""Rank-partitioned frame/task permutations with a resumable sample position."""

import math
import random

from torch.utils.data import Sampler, default_collate


def permutation(size, rng):
    if size == 1:
        return 0, 1
    offset = rng.randrange(size)
    stride = rng.randrange(1, size)
    while math.gcd(stride, size) != 1:
        stride = stride % (size - 1) + 1
    return offset, stride


class WindowSampler(Sampler):
    def __init__(self, dataset, benchmark, rank, world_size, seed, batch_size):
        self.size = len(dataset)
        self.groups = dataset.task_groups if benchmark != "bidex100" else None
        if self.groups is not None and (not self.groups or any(not len(g) for g in self.groups)):
            raise ValueError("Each sampled task must have at least one complete action/video window")
        self.rank, self.world, self.seed = rank, world_size, seed
        self.limit = self.size // world_size // batch_size * batch_size
        if not self.limit:
            raise ValueError("The dataset has fewer valid windows than one distributed batch")
        self.epoch = self.offset = 0

    def __len__(self):
        return self.limit - self.offset

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        if self.groups is None:
            offset, stride = permutation(self.size, rng)
            for i in range(self.offset, self.limit):
                yield (offset + stride * (self.rank + self.world * i)) % self.size
        else:
            order = list(range(len(self.groups)))
            rng.shuffle(order)
            params = [
                permutation(len(g), random.Random(self.seed + 1_000_003 * self.epoch + 97_409 * i))
                for i, g in enumerate(self.groups)
            ]
            for i in range(self.offset, self.limit):
                turn, slot = divmod(self.rank + self.world * i, len(order))
                task = order[slot]
                group = self.groups[task]
                offset, stride = params[task]
                yield int(group[(offset + stride * turn) % len(group)])


class Collate:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, samples):
        text = self.processor.encode_text([s["instruction"] for s in samples])
        fields = (
            "video_pixels",
            "faas_state",
            "faas_state_valid_mask",
            "actions",
            "action_valid_mask",
            "raw_native_q",
            "raw_native_q_valid_mask",
            "hand_type_id",
        )
        for k in fields:
            if k in samples[0]:
                text[k] = default_collate([s[k] for s in samples])
        return text


def batches(loader, sampler, cursor):
    sampler.epoch, sampler.offset = cursor
    while True:
        for batch in loader:
            sampler.offset += batch["video_pixels"].shape[0]
            yield batch
        sampler.epoch += 1
        sampler.offset = 0
