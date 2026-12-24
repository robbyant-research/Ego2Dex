import argparse
from . import build_training_dataset


def main():
    parser = argparse.ArgumentParser(
        description="Open a complete training window from the official dataset."
    )
    parser.add_argument("--benchmark", required=True, choices=("dexjoco", "bench2dex", "bidex100"))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--assets", help="Bench2Dex Assets directory")
    parser.add_argument("--task", action="append")
    parser.add_argument("--episodes-per-task", type=int)
    parser.add_argument("--stats-dir")
    args = parser.parse_args()
    dataset = build_training_dataset(
        args.benchmark,
        args.data_root,
        assets=args.assets,
        tasks=args.task,
        stats_dir=args.stats_dir,
        episodes_per_task=args.episodes_per_task,
    )
    sample = dataset[0]
    print(f"{len(dataset.episodes)} episodes, {len(dataset)} training windows")
    print(sample["instruction"])
    for k, v in sample.items():
        if hasattr(v, "shape"):
            print(k, tuple(v.shape), v.dtype)


if __name__ == "__main__":
    main()
