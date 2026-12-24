"""Train an articulation VAE on user-supplied pose arrays."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ego2dex.articulation import ArticulationVAE


def load_data(path, hands):
    data, valid = {}, {}
    with np.load(path, allow_pickle=False) as archive:
        for hand in hands:
            key = "human_fk21_m" if hand == "human" else hand + "_qpos"
            poses = np.asarray(archive[key], dtype=np.float32)
            mask = np.asarray(archive.get(hand + "_valid", np.ones(len(poses))), dtype=bool)
            if mask.shape != (len(poses),) or not mask.any() or not np.isfinite(poses[mask]).all():
                raise ValueError(f"{hand} needs finite poses and at least one valid row")
            data[hand], valid[hand] = torch.from_numpy(poses), torch.from_numpy(mask)
    if len({len(array) for array in data.values()}) != 1:
        raise ValueError("Use a common row index for the specified hands")
    return data, valid


def train(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads(args.config.read_text())
    if cfg.get("model_type") != "ego2dex_articulation_vae":
        raise ValueError("Expected articulation config.json")
    hands = args.hands
    if len(set(hands)) != len(hands) or set(hands) - set(cfg["hand_order"]):
        raise ValueError("Select distinct hands declared in config.json")
    all_hands = set(cfg["hand_order"])
    cfg["hand_order"] = list(hands)
    cfg["robots"] = {name: cfg["robots"][name] for name in hands if name != "human"}
    if "human" not in hands:
        cfg.pop("human", None)
    if set(hands) != all_hands:
        cfg.pop("input_adapters", None)
    data, valid = load_data(args.data, hands)
    torch.manual_seed(args.seed)
    model = ArticulationVAE(cfg, trainable=True).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    for epoch in range(args.epochs):
        total, updates = 0.0, 0
        for batch in torch.randperm(len(data[hands[0]])).split(args.batch_size):
            losses, means = [], {}
            for hand in hands:
                ids = batch[valid[hand][batch]]
                if not len(ids):
                    continue
                poses = data[hand][ids].to(args.device)
                mu, logvar = model.posterior(hand, poses)
                logvar = logvar.clamp(-20, 10)
                z = mu + torch.randn_like(mu) * (logvar * 0.5).exp()
                estimate = model.hands[hand].reconstruct(z)
                if hand != "human":
                    estimate = estimate.tanh()
                target = model.normalized_pose(hand, poses)
                recon = F.mse_loss(estimate, target)
                kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).mean()
                losses.append(recon + args.kl_weight * kl)
                means[hand] = mu
            if not losses:
                continue
            loss = torch.stack(losses).mean()
            alignment = []
            if args.alignment_weight:
                for left, right in combinations(means, 2):
                    lmask, rmask = valid[left][batch], valid[right][batch]
                    if (lmask & rmask).any():
                        alignment.append(
                            F.mse_loss(means[left][rmask[lmask]], means[right][lmask[rmask]])
                        )
            if alignment:
                loss = loss + args.alignment_weight * torch.stack(alignment).mean()
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
            total += loss.item()
        print(f"epoch={epoch + 1} updates={updates} loss={total / updates:.6f}", flush=True)
    model.eval().save_pretrained(args.output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--hands", nargs="+", required=True)
    parser.add_argument(
        "--data", type=Path, required=True, help="NPZ of aligned poses and optional validity arrays"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--kl-weight", type=float, default=1e-3)
    parser.add_argument(
        "--alignment-weight",
        type=float,
        default=0.0,
        help="Optional MSE between posterior means of paired hands",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if (
        min(args.epochs, args.batch_size) < 1
        or args.lr <= 0
        or min(args.kl_weight, args.alignment_weight) < 0
    ):
        parser.error("Expected positive training sizes/lr and nonnegative loss weights")
    train(args)


if __name__ == "__main__":
    main()
