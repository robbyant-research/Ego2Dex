"""Strict, local loading of Wan foundation and Hugging Face SafeTensors checkpoints."""

import json
import re
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .config import checkpoint_member, robot_config
from .policy import Ego2DexPolicy


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def tensors(path):
    if path.suffix == ".safetensors":
        with safe_open(str(path), framework="pt", device="cpu") as source:
            for key in source.keys():
                yield key, source.get_tensor(key)
    else:
        try:
            state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        except RuntimeError as exc:
            if "mmap" not in str(exc):
                raise
            state = torch.load(path, weights_only=True, map_location="cpu")
        yield from state.get("model_state", state).items()


def indexed_tensors(root, stem):
    index = root / (stem + ".safetensors.index.json")
    if index.is_file():
        mapping = read_json(index)["weight_map"]
        files = sorted(set(mapping.values()))
    else:
        mapping = None
        files = sorted(p.name for p in root.glob(stem + "*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No {stem} SafeTensors files in {root}")
    seen = set()
    for file in files:
        if Path(file).name != file or Path(file).suffix != ".safetensors":
            raise ValueError(f"Invalid shard filename {file}")
        for name, value in tensors(root / file):
            if name in seen or (mapping is not None and mapping.get(name) != file):
                raise ValueError(f"Duplicate or incorrectly indexed tensor {name}")
            seen.add(name)
            yield name, value
    if mapping is not None and seen != set(mapping):
        raise ValueError(f"Missing indexed tensors in {root}")


def foundation_weights(path):
    for name, value in indexed_tensors(path, "diffusion_pytorch_model"):
        name = name.removeprefix("model.")
        block = re.fullmatch(r"blocks\.(\d+)\.(.+)", name)
        key = f"joint_blocks.{block[1]}.video.{block[2]}" if block else "video_model." + name
        yield key, value
    for component, prefix in (
        ("models_t5_umt5-xxl-enc-bf16", "text_encoder.encoder."),
        ("Wan2.2_VAE", "vae_encoder.vae.model."),
    ):
        files = [
            path / (component + ext)
            for ext in (".safetensors", ".pth")
            if (path / (component + ext)).is_file()
        ]
        if len(files) != 1:
            raise FileNotFoundError(f"Expected one {component}.safetensors or .pth in {path}")
        for name, value in tensors(files[0]):
            if component == "Wan2.2_VAE":
                name = name.removeprefix("model.")
            yield prefix + name, value


def assign_tensors(model, weights, *, foundation=False, transfer=False):
    targets = model.state_dict()
    if foundation:
        needed = {
            k
            for k in targets
            if k.startswith(("video_model.", "vae_encoder.", "text_encoder."))
            or re.match(r"joint_blocks\.\d+\.video\.", k)
        }
    else:
        needed = set(targets)
    for name, value in weights:
        if name not in needed:
            raise ValueError(f"Unexpected or duplicate tensor {name}")
        needed.remove(name)
        if not value.is_floating_point() or (
            name.startswith("action_codec.") and value.dtype != torch.float32
        ):
            raise TypeError(f"Unexpected checkpoint dtype for {name}: {value.dtype}")
        if transfer and name == "proprio_encoder.weight":
            if value.shape != (targets[name].shape[0], 72) or targets[name].shape[1] != 82:
                raise ValueError(
                    "Ego transfer requires 72-column source and 82-column robot state projections"
                )
            expanded = value.new_zeros(targets[name].shape)
            expanded[:, :45] = value[:, :45]
            expanded[:, 50:77] = value[:, 45:]
            value = expanded
        if targets[name].shape != value.shape:
            raise ValueError(
                f"Shape mismatch for {name}: expected {targets[name].shape}, got {value.shape}"
            )
        if transfer and name in ("action_codec.latent_mean", "action_codec.latent_scale"):
            continue
        parent, leaf = name.rsplit(".", 1)
        module = model.get_submodule(parent)
        old = getattr(module, leaf)
        if isinstance(old, torch.nn.Parameter):
            value = torch.nn.Parameter(value, requires_grad=old.requires_grad)
        setattr(module, leaf, value)
    if needed:
        raise ValueError(f"Incomplete checkpoint, missing {sorted(needed)[:12]}")
    if any(x.is_meta for x in model.parameters()):
        raise ValueError("Uninitialized parameters after checkpoint load")


def load_checkpoint(path, *, device="cpu", training=False):
    path = Path(path)
    cfg = read_json(path / "config.json")
    if cfg["model_type"] != "ego2dex":
        raise ValueError("Expected an Ego2Dex checkpoint")
    norm = read_json(checkpoint_member(path, cfg.get("normalization_file", "normalization.json")))
    model = Ego2DexPolicy(cfg, norm)
    assign_tensors(model, indexed_tensors(path, "model"))
    if not training:
        for name, child in model.named_children():
            child.to(device=device, dtype=torch.float32 if name == "action_codec" else torch.bfloat16)
        for block in model.joint_blocks:
            block.attention_backend = "flash" if torch.device(device).type == "cuda" else "sdpa"
        model.eval()
    return model


def initialize_policy(benchmark, normalization, vae_dir=None, *, foundation=None, pretrained=None):
    if bool(foundation) == bool(pretrained):
        raise ValueError("Choose exactly one initialization source.")
    source = read_json(Path(pretrained) / "config.json") if pretrained else None
    if source:
        if source["model_type"] != "ego2dex" or source.get("pretraining_steps") != 15000:
            raise ValueError("Expected the Ego2Dex 15k pretraining checkpoint")
        articulation = source["articulation_vae"]
    else:
        vae_dir = Path(vae_dir)
        articulation = read_json(vae_dir / "config.json")
    if articulation["model_type"] != "ego2dex_articulation_vae":
        raise ValueError("Expected an Ego2Dex articulation VAE")
    model = Ego2DexPolicy(
        robot_config(benchmark, articulation, source), normalization, init_action=bool(foundation)
    )
    if foundation:
        assign_tensors(model, foundation_weights(Path(foundation)), foundation=True)
        model.action_codec.hands.load_state_dict(
            load_file(str(vae_dir / "model.safetensors")), strict=True
        )
    else:
        assign_tensors(model, indexed_tensors(Path(pretrained), "model"), transfer=True)
    return model


def save_checkpoint(model, processor, directory, *, shard_bytes=5_000_000_000):
    """All FSDP ranks call together. Only rank zero stages one CPU shard at a time."""
    directory = Path(directory)
    writer = not dist.is_initialized() or dist.get_rank() == 0
    if writer:
        directory.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    groups, group, size = [], [], 0
    for key, tensor in state.items():
        nbytes = tensor.numel() * tensor.element_size()
        if group and size + nbytes > shard_bytes:
            groups.append(group)
            group, size = [], 0
        group.append(key)
        size += nbytes
    if group:
        groups.append(group)
    mapping = {}
    total = 0
    for i, keys in enumerate(groups, 1):
        name = (
            "model.safetensors"
            if len(groups) == 1
            else f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        )
        shard = {}
        for key in keys:
            value = state[key].detach()
            if hasattr(value, "full_tensor"):
                value = value.full_tensor()
            if writer:
                shard[key] = value.cpu().contiguous()
                total += value.numel() * value.element_size()
                mapping[key] = name
        if writer:
            save_file(shard, str(directory / name), metadata={"format": "pt"})
    if writer:
        if len(groups) > 1:
            write_json(
                directory / "model.safetensors.index.json",
                {"metadata": {"total_size": total}, "weight_map": mapping},
            )
        config = {**vars(model.config), "normalization_file": "normalization.json"}
        write_json(directory / "config.json", config)
        write_json(directory / "normalization.json", model.normalization)
        processor.save_pretrained(directory)
