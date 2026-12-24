"""Aggregate episode-level success rates across tasks and evaluation conditions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev


def summarize(paths, benchmark):
    cells = defaultdict(dict)
    bidex = benchmark == "bidex100"
    bounded_rollout = False
    for path in paths:
        with path.open() as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                bounded_rollout |= bool(row.get("smoke"))
                condition = row["domain"] if bidex else row["condition"]
                key = row["task"], condition, int(row["seed"])
                episode = int(row["ep"] if bidex else row["episode"])
                if episode in cells[key]:
                    raise ValueError(f"{path}:{number} duplicates {key}, episode {episode}")
                success = row["success"]
                if not isinstance(success, bool):
                    raise ValueError(f"{path}:{number} has invalid success flag")
                if bidex:
                    score, maximum = row["score"], row["max_score"]
                    if not 0 <= score <= maximum or maximum <= 0:
                        raise ValueError(f"{path}:{number} has invalid subtask scores")
                    # BiDex records final success separately from latched subtask credit.
                    values = (float(success), score / maximum)
                else:
                    values = (float(success),)
                cells[key][episode] = values
    if not cells:
        raise ValueError("No episode results")

    task_count, expected_conditions, per_seed = {
        "dexjoco": (11, {"spatial", "spatial+dynamics", "spatial+appearance"}, 50),
        "bench2dex": (8, {"none", "cov_only", "inv_only", "inv_cov"}, 50),
        "bidex100": (106, {"in_domain", "out_of_domain"}, 25),
    }[benchmark]
    expected_seeds = {"in_domain": {0, 1}, "out_of_domain": {2, 3}}
    tasks = {task for task, _, _ in cells}
    conditions = sorted({c for _, c, _ in cells})
    complete = (
        not bounded_rollout and len(tasks) == task_count and set(conditions) == expected_conditions
    )
    for task in tasks:
        for condition in conditions:
            seeds = expected_seeds.get(condition, set()) if bidex else {0, 1, 2}
            present = {s for t, c, s in cells if (t, c) == (task, condition)}
            complete &= present == seeds
    complete &= all(set(episodes) == set(range(per_seed)) for episodes in cells.values())
    metrics = ("success_percent", "progress_percent") if bidex else ("success_percent",)
    result = dict(
        benchmark=benchmark,
        episodes=sum(map(len, cells.values())),
        tasks=len(tasks),
        complete=complete,
        conditions={},
    )
    for i, metric in enumerate(metrics):
        by_condition = defaultdict(lambda: defaultdict(list))
        by_seed = defaultdict(list)
        for (task, condition, seed), episodes in cells.items():
            cell = 100 * mean(e[i] for e in episodes.values())
            by_condition[condition][task].append(cell)
            by_seed[seed].append(cell)
        for condition, values in by_condition.items():
            result["conditions"].setdefault(condition, {})[metric] = mean(
                mean(v) for v in values.values()
            )
        result[metric] = mean(v[metric] for v in result["conditions"].values())
        if not bidex:
            seed_rates = {k: mean(v) for k, v in sorted(by_seed.items())}
            result["success_by_seed"] = seed_rates
            if len(seed_rates) > 1:
                result["success_seed_std"] = stdev(seed_rates.values())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=["dexjoco", "bench2dex", "bidex100"])
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    summary = summarize(args.files, args.benchmark)
    print(json.dumps(summary, indent=2))
    if args.require_complete and not summary["complete"]:
        parser.exit(1, "Incomplete evaluation matrix\n")


if __name__ == "__main__":
    main()
