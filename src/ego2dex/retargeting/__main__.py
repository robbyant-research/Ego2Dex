"""Retarget wrist-local human FK21 positions (metres) to right-hand robot joints (radians)."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np


def initial_ik(points, assets, cal, device):
    import torch
    from .kinematics import FingertipKinematics

    names = [p["link"] for p in cal["points"]]
    urdf = assets if assets.is_file() else assets / (cal["hand_id"] + ".urdf")
    model = FingertipKinematics(urdf, names[0], names[4::4], cal["joint_names"], device)
    rotation = torch.tensor(cal["rotation"], dtype=torch.float32, device=device)
    wrist = torch.tensor(cal["wrist_offset_m"], dtype=torch.float32, device=device)
    targets = points[:, 4 : len(names) : 4]
    result = []
    for first in range(0, len(points), 1280):
        chunk = targets[first : first + 1280]
        target = torch.from_numpy(chunk).to(device) @ rotation.T + wrist
        current = torch.zeros((len(chunk), model.count), device=device, requires_grad=True)
        optimizer = torch.optim.AdamW([current], lr=0.05)
        for _ in range(1000):
            optimizer.zero_grad()
            estimate = model(model.angles(current.tanh()))
            # Keep per-pose gradients consistent for full and partial batches.
            loss = torch.nn.functional.mse_loss(estimate, target, reduction="sum") / (
                1280 * target[0].numel()
            )
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            result.append(model.angles(current.tanh()).cpu().numpy())
    return np.concatenate(result)


def refine(points, seeds, assets, cal):
    from .function_geometry import FingertipGeometryRefiner
    from .ik_refiner import IKRefiner
    from .solver import StatelessRetargeter

    pairwise = StatelessRetargeter(assets, cal)
    middle = IKRefiner(assets, cal)
    final = FingertipGeometryRefiner(assets, cal, collision=False)
    qpos = np.full((len(points), len(cal["joint_names"])), np.nan, np.float32)
    tips = np.full((len(points), len(final.tip_ids), 3), np.nan, np.float32)
    valid = np.zeros(len(points), bool)
    for i, (human, initial) in enumerate(zip(points, seeds)):
        try:
            first = pairwise.retarget(human)
            second = middle.retarget(human, initial, first)
            q = final.retarget(human, initial, first, second)
            xyz, _ = final.robot.evaluate(q)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            warnings.warn(
                f"{cal['hand_id']} frame {i} could not be retargeted: {exc}", stacklevel=2
            )
            continue
        qpos[i] = q
        tips[i] = (xyz[final.tip_ids] - final.wrist) @ final.rotation
        valid[i] = (
            np.isfinite(q).all()
            and np.all(q >= final.robot.limits[:, 0] - 1e-6)
            and np.all(q <= final.robot.limits[:, 1] + 1e-6)
        )
    return qpos, tips, valid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="NumPy .npy array [N,21,3] in metres"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--assets", type=Path, help="Prepared directory of hand URDFs and meshes")
    source.add_argument(
        "--urdf", type=Path, help="Use a compatible hand URDF directly; select one hand"
    )
    parser.add_argument(
        "--calibration", type=Path, default=Path(__file__).with_name("calibration.json")
    )
    parser.add_argument(
        "--hands",
        nargs="+",
        help="Keys in the selected calibration file; defaults to all configured hands",
    )
    parser.add_argument("--output", type=Path, required=True, help="New output .npz")
    parser.add_argument("--device", default="cpu", help="Torch device for the initial IK fit")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    points = np.load(args.input, allow_pickle=False).astype(np.float32)
    if (
        points.ndim != 3
        or points.shape[1:] != (21, 3)
        or not len(points)
        or not np.isfinite(points).all()
    ):
        parser.error("Expected nonempty, finite [N,21,3] FK21 input")
    if (
        np.linalg.norm(points[:, 0], axis=-1).max() > 1e-5
        or np.linalg.norm(points, axis=-1).max() > 0.5
    ):
        parser.error("Input must be wrist-centered and expressed in metres")
    calibration = json.loads(args.calibration.read_text())
    hands = args.hands or list(calibration)
    if not hands or len(set(hands)) != len(hands) or set(hands) - set(calibration):
        parser.error("--hands must select distinct hands in the calibration file")
    if args.urdf and len(hands) != 1:
        parser.error("--urdf requires one calibrated hand")
    assets = args.urdf or args.assets
    output = {}
    for hand in hands:
        cal = calibration[hand]
        seeds = initial_ik(points, assets, cal, args.device)
        q, tips, valid = refine(points, seeds, assets, cal)
        output.update(
            {
                hand + "_qpos": q,
                hand + "_tips_m": tips,
                hand + "_valid": valid,
                hand + "_joint_names": np.array(cal["joint_names"]),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **output)


if __name__ == "__main__":
    main()
