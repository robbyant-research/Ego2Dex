"""Post-train an Ego2Dex robot policy on one GPU or with torchrun/FSDP2."""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

try:
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
except ImportError:  # PyTorch 2.5 exposed FSDP2 under its composable API.
    from torch.distributed._composable.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader

from ego2dex.model import Ego2DexProcessor
from ego2dex.model.checkpoint import initialize_policy, load_checkpoint
from .data import Collate, WindowSampler, batches
from .state import find_resume, restore_training_state, save_training_checkpoint


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", required=True, choices=("dexjoco", "bench2dex", "bidex100"))
    p.add_argument("--init", required=True, choices=("scratch", "ego"))
    p.add_argument("--data-root", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--vae", type=Path)
    p.add_argument("--foundation", type=Path)
    p.add_argument("--pretrained", type=Path)
    p.add_argument("--stats-dir", type=Path)
    p.add_argument("--assets", type=Path, help="Optional local benchmark assets")
    p.add_argument(
        "--max-steps", type=int, help="Optimizer schedule length (20000 Bench2Dex, 30000 elsewhere)"
    )
    p.add_argument("--stop-after", type=int, help="Save and stop at this optimizer step")
    p.add_argument("--save-every", type=int, default=10000)
    p.add_argument("--batch-size", type=int, default=32, help="Per-GPU microbatch")
    p.add_argument(
        "--grad-accum", type=int, help="Default targets global batch 256, or 512 for BiDex-100"
    )
    p.add_argument("--task", action="append", help="Optional task subset")
    p.add_argument("--episodes-per-task", type=int, help="Optional data limit per task")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume", nargs="?", const="latest", help="Completed step directory, or latest in output"
    )
    p.add_argument(
        "--gradient-checkpointing", action="store_true", help="Recompute the paired transformer layers"
    )
    p.add_argument("--attention", choices=("flash", "sdpa"), default="flash")
    args = p.parse_args()
    if args.max_steps is None:
        args.max_steps = 20000 if args.benchmark == "bench2dex" else 30000
    if not args.resume:
        if args.init == "scratch" and (not args.vae or not args.foundation):
            p.error("Scratch initialization requires --foundation and --vae")
        if args.init == "ego" and not args.pretrained:
            p.error("Ego initialization requires --pretrained")
    if args.max_steps < 1 or args.save_every < 1 or args.batch_size < 1 or args.workers < 0:
        p.error("Steps and batch size must be positive, and worker count nonnegative")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.max_steps:
        p.error("--stop-after must be between 1 and --max-steps")
    return args


def distribute(model, world, device):
    # Convert each group to FP32 master weights immediately before sharding it.
    # Frozen perception is BF16, and the small FP32 hand codec runs replicated.
    replicated_codec = model.action_codec
    del model.action_codec
    dtype = torch.bfloat16
    model._training_dtype = dtype
    mesh = init_device_mesh(device.type, (world,)) if world > 1 else None
    precision = MixedPrecisionPolicy(
        param_dtype=dtype, reduce_dtype=torch.float32, cast_forward_inputs=False
    )

    def prepare(module, target_dtype):
        module.to(dtype=target_dtype)
        if world > 1:
            fully_shard(module, mesh=mesh, mp_policy=precision)
        else:
            module.to(device)

    for block in model.joint_blocks:
        prepare(block, torch.float32)
    for block in model.text_encoder.encoder.blocks:
        prepare(block, dtype)
    prepare(model.text_encoder, dtype)
    prepare(model.vae_encoder, dtype)
    for top in (model.action_backbone, model.proprio_encoder, model.video_model):
        top.to(dtype=torch.float32)
    if world > 1:
        fully_shard(model, mesh=mesh, mp_policy=precision)
    else:
        model.to(device)
    model.action_codec = replicated_codec.to(device)
    return model.train()


def lr_at(step, total):
    warmup = int(total * 0.05)
    if step < warmup:
        return 1e-4 * step / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 1e-4 * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def main():
    args = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("Post-training the full model requires a CUDA GPU.")
    world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(args.seed)
    target_batch = 512 if args.benchmark == "bidex100" else 256
    accumulation = args.grad_accum
    if accumulation is None:
        if target_batch % (world * args.batch_size):
            raise ValueError("Set --grad-accum explicitly for this nonstandard global batch size")
        accumulation = target_batch // (world * args.batch_size)
    if accumulation <= 0:
        raise ValueError("--grad-accum must be positive")
    from ego2dex.data import build_training_dataset, load_stats

    resume = find_resume(args.output_dir, args.resume) if args.resume else None
    if resume is None:
        stats = load_stats(args.benchmark, stats_dir=args.stats_dir)
        if args.init == "scratch":
            processor = Ego2DexProcessor.from_foundation(args.foundation)
            model = initialize_policy(args.benchmark, stats, args.vae, foundation=args.foundation)
        else:
            processor = Ego2DexProcessor.from_pretrained(args.pretrained)
            model = initialize_policy(args.benchmark, stats, args.vae, pretrained=args.pretrained)
    else:
        model = load_checkpoint(resume / "hf_ckpt", training=True)
        processor = Ego2DexProcessor.from_pretrained(resume / "hf_ckpt")
        if model.config.benchmark != args.benchmark:
            raise ValueError("The resume checkpoint belongs to a different benchmark")
        if (
            args.stats_dir is not None
            and load_stats(args.benchmark, stats_dir=args.stats_dir) != model.normalization
        ):
            raise ValueError("Explicit --stats-dir differs from the saved checkpoint normalization")
    dataset = build_training_dataset(
        args.benchmark,
        args.data_root,
        processor=processor,
        vae_dir=args.vae,
        assets=args.assets,
        normalization=model.normalization,
        tasks=args.task,
        episodes_per_task=args.episodes_per_task,
    )
    sampler = WindowSampler(
        dataset, args.benchmark, rank, world, args.seed, args.batch_size * accumulation
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.workers,
        collate_fn=Collate(processor),
        pin_memory=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(args.seed + rank),
    )
    model.gradient_checkpointing = args.gradient_checkpointing
    for block in model.joint_blocks:
        block.attention_backend = args.attention
    model = distribute(model, world, device)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=1e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01, fused=True
    )
    settings = dict(
        benchmark=args.benchmark,
        init=args.init,
        seed=args.seed,
        world_size=world,
        batch_size=args.batch_size,
        grad_accum=accumulation,
        max_steps=args.max_steps,
        data_windows=len(dataset),
        tasks=args.task,
        episodes_per_task=args.episodes_per_task,
        attention=args.attention,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    step, cursor = restore_training_state(resume, optimizer, settings) if resume else (0, (0, 0))
    stream = batches(loader, sampler, cursor)
    end = args.stop_after or args.max_steps
    if rank == 0:
        print(json.dumps(dict(settings, start_step=step, stop_step=end)), flush=True)
    while step < end:
        lr = lr_at(step, args.max_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(accumulation):
            if world > 1:
                model.set_requires_gradient_sync(micro == accumulation - 1)
            batch = {k: v.to(device, non_blocking=True) for k, v in next(stream).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=world == 1):
                loss = model(**batch)
            (loss / accumulation).backward()
            losses.append(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True)
        optimizer.step()
        step += 1
        value = torch.stack(losses).mean()
        if world > 1:
            dist.all_reduce(value)
            value /= world
        if rank == 0:
            print(
                json.dumps(dict(step=step, loss=float(value), grad_norm=float(norm), lr=lr)), flush=True
            )
        if step % args.save_every == 0 or step == end:
            save_training_checkpoint(
                args.output_dir, step, model, processor, optimizer, sampler, settings
            )
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
