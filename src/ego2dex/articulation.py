"""Hand articulation encoder and decoder for Ego2Dex checkpoints."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file
from torch import nn


def _stack(width, heads, intermediate, depth):
    layers = nn.ModuleList()
    for _ in range(depth):
        layers.append(nn.ModuleDict({
            "norm1": nn.LayerNorm(width),
            "attention": nn.MultiheadAttention(width, heads, batch_first=True),
            "norm2": nn.LayerNorm(width),
            "ffn": nn.Sequential(nn.Linear(width, intermediate), nn.GELU(),
                                 nn.Linear(intermediate, width)),
        }))
    layers.append(nn.LayerNorm(width))
    return layers


def _transform(tokens, layers):
    for index in range(len(layers) - 1):
        layer = layers[index]
        normalized = layer["norm1"](tokens)
        attended = layer["attention"](normalized, normalized, normalized, need_weights=False)[0]
        tokens = tokens + attended
        tokens = tokens + layer["ffn"](layer["norm2"](tokens))
    return layers[-1](tokens)


class _PoseModel(nn.Module):
    """Tokenize one pose and reconstruct its joints with learned queries."""

    def __init__(self, joints, channels, config):
        super().__init__()
        width = config["hidden_size"]
        latent = config["latent_dim"]
        stack_args = (width, config["num_attention_heads"],
                      config["intermediate_size"], config["num_hidden_layers"])
        self.token_weight = nn.Parameter(torch.empty(joints, channels, width))
        self.token_bias = nn.Parameter(torch.empty(joints, width))
        self.cls = nn.Parameter(torch.empty(1, 1, width))
        self.encoder = _stack(*stack_args)
        self.mu = nn.Linear(width, latent)
        self.logvar = nn.Linear(width, latent)
        self.decoder = nn.Module()
        self.decoder.condition = nn.Linear(latent, width)
        self.decoder.query = nn.Parameter(torch.empty(joints, width))
        self.decoder.stack = _stack(*stack_args)
        self.decoder.readout_weight = nn.Parameter(torch.empty(joints, width, channels))
        self.decoder.readout_bias = nn.Parameter(torch.empty(joints, channels))

    def summarize(self, pose):
        tokens = torch.einsum("njc,jcw->njw", pose, self.token_weight) + self.token_bias
        prefix = self.cls.expand(pose.shape[0], -1, -1)
        summary = _transform(torch.cat((prefix, tokens), dim=1), self.encoder)[:, 0]
        return summary

    def compress(self, pose):
        return self.mu(self.summarize(pose))

    def reconstruct(self, code):
        decoder = self.decoder
        tokens = decoder.condition(code)[:, None, :] + decoder.query
        hidden = _transform(tokens, decoder.stack)
        return torch.einsum("njw,jwc->njc", hidden, decoder.readout_weight) + decoder.readout_bias


class ArticulationVAE(nn.Module):
    """Encode wrist-local human points or canonical robot joint angles in FP32."""

    def __init__(self, config, *, trainable=False):
        super().__init__()
        self.config = config
        self.hands = nn.ModuleDict()
        for hand in config["hand_order"]:
            if hand == "human":
                self.hands[hand] = _PoseModel(21, 3, config)
            else:
                limits = torch.tensor(config["robots"][hand]["limits"], dtype=torch.float32)
                self.register_buffer(f"{hand}_limits", limits, persistent=False)
                self.hands[hand] = _PoseModel(len(limits), 1, config)
        if trainable:
            for model in self.hands.values():
                for weight in (model.token_weight, model.cls, model.decoder.query,
                               model.decoder.readout_weight):
                    nn.init.normal_(weight, std=config["hidden_size"] ** -0.5)
                nn.init.zeros_(model.token_bias)
                nn.init.zeros_(model.decoder.readout_bias)
        self.requires_grad_(trainable)
        self.train(trainable)

    @classmethod
    def from_pretrained(cls, directory, device="cpu"):
        directory = Path(directory)
        config = json.loads((directory / "config.json").read_text())
        if config["model_type"] != "ego2dex_articulation_vae":
            raise ValueError("Expected an Ego2Dex articulation checkpoint")
        with torch.random.fork_rng(devices=[]):
            model = cls(config)
        model.hands.load_state_dict(load_file(str(directory / "model.safetensors")))
        return model.to(device=device)

    def save_pretrained(self, directory):
        directory = Path(directory)
        if directory.exists():
            raise FileExistsError(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent) as tmp:
            staging = Path(tmp) / "checkpoint"
            staging.mkdir()
            (staging / "config.json").write_text(json.dumps(self.config, indent=2) + "\n")
            weights = {name: tensor.detach().cpu().contiguous() for name, tensor in self.hands.state_dict().items()}
            save_file(weights, str(staging / "model.safetensors"), metadata={"format": "pt"})
            staging.rename(directory)

    def _vector(self, value, shape):
        ref = next(self.parameters())
        if ref.dtype != torch.float32:
            raise ValueError("Articulation inference requires FP32 weights")
        vector = torch.as_tensor(value, device=ref.device, dtype=ref.dtype)
        if vector.shape[-len(shape):] != shape or not torch.isfinite(vector).all():
            raise ValueError(f"Expected finite input with trailing dimensions {tuple(shape)}")
        return vector

    def normalized_pose(self, hand, pose):
        """Convert physical poses to normalized joint tokens [...,J,C]."""
        joints, channels = self.hands[hand].token_weight.shape[:2]
        shape = (joints, channels) if hand == "human" else (joints,)
        pose = self._vector(pose, shape)
        if hand == "human":
            if torch.any(pose[..., 0, :].abs() > 1e-6):
                raise ValueError("Express human keypoints in wrist-local coordinates")
            return pose / self.config["human"]["coordinate_scale_m"]
        low, high = getattr(self, f"{hand}_limits").unbind(-1)
        values = 2 * (pose - low) / (high - low) - 1
        if torch.any(values.abs() > 1.0001):
            raise ValueError(f"Joint limits exceeded for {hand}")
        return values.unsqueeze(-1)

    def posterior(self, hand, pose):
        """Return differentiable posterior mean and log variance for physical poses."""
        values = self.normalized_pose(hand, pose)
        model = self.hands[hand]
        summary = model.summarize(values.reshape(-1, *values.shape[-2:]))
        shape = (*values.shape[:-2], self.config["latent_dim"])
        return model.mu(summary).reshape(shape), model.logvar(summary).reshape(shape)

    @torch.no_grad()
    def encode(self, hand, pose):
        with torch.autocast(next(self.parameters()).device.type, enabled=False):
            values = self.normalized_pose(hand, pose)
            latent = self.hands[hand].compress(values.reshape(-1, *values.shape[-2:]))
            return latent.reshape(*values.shape[:-2], self.config["latent_dim"])

    @torch.no_grad()
    def decode(self, hand, latent):
        latent = self._vector(latent, (self.config["latent_dim"],))
        with torch.autocast(latent.device.type, enabled=False):
            output = self.hands[hand].reconstruct(latent.reshape(-1, self.config["latent_dim"]))
            if hand == "human":
                points = output * self.config["human"]["coordinate_scale_m"]
                points[:, 0, :] = 0
                return points.reshape(*latent.shape[:-1], 21, 3)
            low, high = getattr(self, f"{hand}_limits").unbind(-1)
            angles = low + (output.squeeze(-1).tanh() + 1) * 0.5 * (high - low)
            return angles.reshape(*latent.shape[:-1], len(low))
