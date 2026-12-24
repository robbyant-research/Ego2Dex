"""Atomic HF checkpoints and same-run optimizer, sampling and RNG restoration."""

import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from ego2dex.model.checkpoint import save_checkpoint


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def barrier():
    if dist.is_initialized():
        dist.barrier()


def find_resume(output, resume):
    if resume != "latest":
        path = Path(resume)
        return path.parent if path.name == "hf_ckpt" else path
    entries = sorted(p for p in Path(output).glob("step-*") if (p / "training").is_dir())
    if not entries:
        raise FileNotFoundError(f"No completed training checkpoint in {output}")
    return entries[-1]


def optimizer_state(optimizer):
    state = optimizer.state_dict()
    for key, fields in list(state["state"].items()):
        saved = {}
        for name, value in fields.items():
            if isinstance(value, DTensor):
                value = value.to_local()
            saved[name] = value.detach().cpu() if torch.is_tensor(value) else value
        state["state"][key] = saved
    return state


def save_training_checkpoint(output, step, model, processor, optimizer, sampler, settings):
    output = Path(output)
    final = output / f"step-{step:06d}"
    stage = [None]
    if rank() == 0:
        output.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(final)
        stage[0] = tempfile.mkdtemp(dir=output, prefix=f".step-{step:06d}-")
    if dist.is_initialized():
        dist.broadcast_object_list(stage, src=0)
    stage = Path(stage[0])
    save_checkpoint(model, processor, stage / "hf_ckpt")
    directory = stage / "training"
    directory.mkdir(exist_ok=True)
    rng = np.random.get_state()
    state = dict(
        step=step,
        settings=settings,
        cursor=(sampler.epoch, sampler.offset),
        optimizer=optimizer_state(optimizer),
        torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        python_rng=random.getstate(),
        numpy_rng=(rng[0], rng[1].tolist(), *rng[2:]),
    )
    torch.save(state, directory / f"rank-{rank():05d}.pt")
    barrier()
    if rank() == 0:
        os.rename(stage, final)
    barrier()
    return final


def restore_training_state(path, optimizer, settings):
    state = torch.load(
        Path(path) / "training" / f"rank-{rank():05d}.pt", weights_only=True, map_location="cpu"
    )
    if state["settings"] != settings:
        changed = {
            k
            for k in set(settings) | set(state["settings"])
            if settings.get(k) != state["settings"].get(k)
        }
        raise ValueError(f"Resume requires the same training settings: {sorted(changed)}")
    saved = state["optimizer"]
    for group, current in zip(saved["param_groups"], optimizer.param_groups, strict=True):
        for key, param in zip(group["params"], current["params"], strict=True):
            if isinstance(param, DTensor):
                for name, tensor in saved["state"].get(key, {}).items():
                    if name in ("exp_avg", "exp_avg_sq"):
                        saved["state"][key][name] = DTensor.from_local(
                            tensor.to(param.device),
                            param.device_mesh,
                            param.placements,
                            shape=param.shape,
                            stride=param.stride(),
                            run_check=False,
                        )
    optimizer.load_state_dict(saved)
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    random.setstate(state["python_rng"])
    algorithm, values, *extra = state["numpy_rng"]
    np.random.set_state((algorithm, np.array(values, dtype=np.uint32), *extra))
    return state["step"], state["cursor"]
