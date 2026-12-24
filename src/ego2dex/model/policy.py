"""Ego2Dex joint RGB/action rectified-flow policy."""

from collections import OrderedDict
from types import SimpleNamespace
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .action_dit import ActionDiT
from .codec import PolicyCodec
from .joint_block import OpenWAMJointBlock, build_joint_attention_mask
from .wan.dit import WanModel
from .wan.dit_forward import build_time_modulation
from .wan.text_encoder import WanTextEncoder
from .wan.vae import WanVideoVAE38


class FrozenText(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.cache_enabled = False
        self.clear_cache()

    def clear_cache(self):
        self.cache = OrderedDict()
        self.cache_bytes = 0

    def _apply(self, fn, recurse=True):
        self.clear_cache()
        return super()._apply(fn, recurse=recurse)

    @torch.no_grad()
    def forward(self, ids, mask):
        if not self.cache_enabled:
            return self.encoder(ids, mask).masked_fill(~mask[..., None], 0)
        key = (
            tuple(ids.shape),
            ids.cpu().numpy().tobytes(),
            mask.cpu().numpy().tobytes(),
            str(ids.device),
            torch.get_autocast_dtype(ids.device.type)
            if torch.is_autocast_enabled(ids.device.type)
            else None,
        )
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        context = self.encoder(ids, mask).masked_fill(~mask[..., None], 0)
        limit = 512 * 1024**2
        if context.nbytes <= limit:
            while len(self.cache) >= 128 or self.cache_bytes + context.nbytes > limit:
                _, evicted = self.cache.popitem(last=False)
                self.cache_bytes -= evicted.nbytes
            self.cache[key] = context
            self.cache_bytes += context.nbytes
        return context


class FrozenVideoVAE(nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, pixels):
        return self.vae.batch_encode(pixels.to(next(self.vae.parameters()).dtype), pixels.device)


class Sample(NamedTuple):
    actions: torch.Tensor
    rgb_latents: torch.Tensor
    hand_qpos: torch.Tensor
    hand_valid_mask: torch.Tensor


def sigmas(steps, shift, device):
    u = torch.linspace(1.0, 0.0, steps + 1, device=device)
    return shift * u / (1 + (shift - 1) * u)


def noise(shape, device, dtype, generator):
    source = device if generator is None else generator.device
    return torch.randn(shape, device=source, generator=generator, dtype=torch.float32).to(device, dtype)


def training_times(batch_size, shift, reference):
    # The source samples indices on the CPU independently for video and actions.
    ids = torch.randint(1000, (batch_size,), device="cpu")
    schedule = sigmas(1000, shift, "cpu")[:-1]
    times = schedule * 1000.0
    weights = torch.exp(-2 * ((times - 500) / 1000) ** 2)
    weights = weights - weights.min()
    weights = weights * (1000 / weights.sum())
    return schedule[ids].to(reference), times[ids].to(reference), weights[ids].to(reference.device)


def valid_mse(prediction, target, valid):
    error = torch.where(valid, (prediction.float() - target.float()).square(), 0.0)
    return error.flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)


def stable_velocity(previous, current, threshold=0.99):
    """Cosine agreement across every row in both video and action velocities."""
    for old, new in zip(previous, current):
        old, new = old.flatten(1).float(), new.flatten(1).float()
        old_norm = torch.linalg.vector_norm(old, dim=1)
        new_norm = torch.linalg.vector_norm(new, dim=1)
        cosine = F.cosine_similarity(old, new, dim=1, eps=1e-8)
        valid = old_norm.isfinite() & new_norm.isfinite() & (old_norm > 1e-8) & (new_norm > 1e-8)
        if not (valid & cosine.isfinite() & (cosine >= threshold)).all():
            return False
    return True


class Ego2DexPolicy(nn.Module):
    def __init__(self, config, normalization, *, init_action=False):
        super().__init__()
        self.config = SimpleNamespace(**config)
        self.normalization = normalization
        c = self.config
        wc = c.wan_config
        # All foundation tensors are filled by the checkpoint reader. Only the
        # newly introduced action and state weights use random initialization.
        with torch.random.fork_rng(devices=[]), torch.device("cpu" if init_action else "meta"):
            torch.random.default_generator.manual_seed(c.initialization_seed)
            action = ActionDiT(
                action_dim=c.generation_action_dim,
                dim=c.action_hidden_dim,
                ffn_dim=c.action_ffn_dim,
                num_heads=wc["num_heads"],
                num_layers=wc["num_layers"],
                video_dim=wc["dim"],
                bridge_layers=tuple(range(wc["num_layers"])),
                variant="joint_self_attn",
                attn_head_dim=wc["dim"] // wc["num_heads"],
                text_dim=wc["text_dim"],
                freq_dim=wc["freq_dim"],
                shift_action=c.shift_action,
            )
            self.proprio_encoder = nn.Linear(c.conditioning_state_dim, wc["text_dim"])
        self.proprio_encoder.requires_grad_(c.condition_on_state)
        with torch.device("meta"):
            video = WanModel(**wc)
            self.text_encoder = FrozenText(WanTextEncoder(**c.text_encoder_config))
            self.vae_encoder = FrozenVideoVAE(WanVideoVAE38(**c.vae_config))
        self.joint_blocks = nn.ModuleList(
            OpenWAMJointBlock(v, a) for v, a in zip(video.blocks, action.blocks)
        )
        video.blocks, action.blocks = nn.ModuleList(), nn.ModuleList()
        self.video_model, self.action_backbone = video, action
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            self.action_codec = PolicyCodec(c.articulation_vae, normalization["hand_latent"])
        self.gradient_checkpointing = False

    @property
    def device(self):
        return self.video_model.patch_embedding.weight.device

    @property
    def compute_dtype(self):
        return getattr(self, "_training_dtype", self.video_model.patch_embedding.weight.dtype)

    def train(self, mode=True):
        super().train(mode)
        self.text_encoder.eval()
        self.text_encoder.clear_cache()
        self.text_encoder.cache_enabled = not mode and not hasattr(self, "_training_dtype")
        self.vae_encoder.eval()
        self.action_codec.eval()
        return self

    def load_state_dict(self, *args, **kwargs):
        self.text_encoder.clear_cache()
        return super().load_state_dict(*args, **kwargs)

    @classmethod
    def from_pretrained(cls, path, device="cpu"):
        from .checkpoint import load_checkpoint

        return load_checkpoint(path, device=device).eval()

    def save_pretrained(self, path, processor):
        from .checkpoint import save_checkpoint

        save_checkpoint(self, processor, path)

    def _video(self, frames):
        if frames.ndim == 4:
            frames = frames[:, None]
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("Expected RGB [B,T,3,H,W]")
        if tuple(frames.shape[-2:]) != (self.config.video_height, self.config.video_width):
            raise ValueError("Use the checkpoint processor to resize RGB frames.")
        pixels = frames.transpose(1, 2).to(self.device)
        if pixels.dtype == torch.uint8:
            pixels = pixels.float().div(127.5).sub(1.0)
        return self.vae_encoder(pixels.contiguous()).to(self.compute_dtype)

    def _context(self, ids, mask, state, valid):
        ids = ids.to(self.device)
        mask = mask.to(self.device, torch.bool)
        positions = torch.arange(1, mask.shape[1] + 1, device=mask.device)
        last = int(torch.where(mask, positions, 0).max().item())
        width = min(mask.shape[1], next(n for n in (32, 64, 128, 256, 512) if n >= last))
        mask = mask[:, :width].contiguous()
        context = self.text_encoder(ids[:, :width].contiguous(), mask).to(self.compute_dtype)
        if self.config.condition_on_state:
            if (
                state is None
                or valid is None
                or state.shape != valid.shape
                or state.shape[-1] != self.config.conditioning_state_dim
            ):
                raise ValueError(
                    "Expected current state and validity at the checkpoint conditioning width"
                )
            valid = valid.to(self.device, torch.bool)
            state = torch.where(valid, state.to(self.device), 0.0).to(self.compute_dtype)
            enabled = valid.any(-1, keepdim=True)
            token = torch.where(enabled, self.proprio_encoder(state), 0.0)
            context = torch.cat((context, token[:, None]), 1)
            mask = torch.cat((mask, enabled), 1)
        return context, mask

    def predict_velocity(self, video, actions, video_time, action_time, context, context_mask):
        vm, ab = self.video_model, self.action_backbone
        z = video.to(self.compute_dtype)
        vt, vmod = build_time_modulation(
            vm,
            video_time.to(z),
            z,
            patch_size=(1, 2, 2),
            fuse_vae_embedding_in_latents=True,
            force_per_token_t_mod=True,
            num_clean_prefix_frames=0,
            zero_clean_prefix_t_mod=True,
            has_first_frame_latents=True,
            deduplicate=True,
        )
        vcontext = vm.text_embedding(context.to(z))
        vx = vm.patchify(z)
        f, h, w = vx.shape[2:]
        vx = vx.flatten(2).transpose(1, 2).contiguous()
        vf = (
            torch.cat(
                (
                    vm.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
                    vm.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
                    vm.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
                ),
                -1,
            )
            .reshape(f * h * w, 1, -1)
            .to(z.device)
        )
        ax = ab.action_encoder(actions.to(self.compute_dtype))
        at = ab.time_projection(ab.time_embedding(action_time.to(ax)))
        acontext = ab.text_embedding(context.to(ax))
        af = ab._get_rope_freqs(actions.shape[1]).to(z.device)
        mask = build_joint_attention_mask(vx.shape[1], ax.shape[1], h * w, z.device)
        for block in self.joint_blocks:
            block.first_frame_tokens = h * w
            args = (vx, ax, vmod, at, vcontext, acontext, context_mask, vf, af, mask)
            if self.training and self.gradient_checkpointing:
                vx, ax = checkpoint(block, *args, use_reentrant=False)
            else:
                vx, ax = block(*args)
        return vm.unpatchify(vm.head(vx, vt), (f, h, w)), ab.action_decoder(ax)

    def forward(
        self,
        *,
        video_pixels,
        input_ids,
        attention_mask,
        faas_state,
        faas_state_valid_mask,
        actions,
        action_valid_mask,
        raw_native_q,
        raw_native_q_valid_mask,
        hand_type_id=None,
    ):
        c = self.config
        latent = self._video(video_pixels)
        context, mask = self._context(input_ids, attention_mask, faas_state, faas_state_valid_mask)
        active = self.action_codec.active_hands(raw_native_q_valid_mask, c.benchmark, hand_type_id)
        code = self.action_codec.transform(raw_native_q, active, c.benchmark, hand_type_id)
        actions = torch.cat((actions[..., :18], code.flatten(-2)), -1)
        valid = torch.cat(
            (action_valid_mask[..., :18], active[..., None].expand(*active.shape, 32).flatten(-2)), -1
        )
        actions = torch.where(valid, actions, 0.0)
        if not valid.flatten(1).any(-1).all():
            raise ValueError("Sample has no valid action targets")
        vs, vt, vw = training_times(len(actions), c.shift_video, latent)
        a_s, at, aw = training_times(len(actions), c.shift_action, actions)
        vn, an = torch.randn_like(latent), torch.randn_like(actions)
        vs, a_s = vs[:, None, None, None, None], a_s[:, None, None]
        video = (1 - vs) * latent + vs * vn
        video[:, :, :1] = latent[:, :, :1]
        ap_input = (1 - a_s) * actions + a_s * an
        vp, ap = self.predict_velocity(video, ap_input, vt, at, context, mask)
        vp, target = vp[:, :, 1:], (vn - latent)[:, :, 1:]
        vl = valid_mse(vp, target, torch.ones_like(vp, dtype=torch.bool)) * vw
        error_target = an - actions
        wrist = valid_mse(ap[..., :18], error_target[..., :18], valid[..., :18]) * aw
        hand = valid_mse(ap[..., 18:], error_target[..., 18:], valid[..., 18:]) * aw
        ww = valid[..., :18].flatten(1).any(-1).float() * c.action_wrist_weight
        hw = valid[..., 18:].flatten(1).any(-1).float() * c.action_latent_weight
        return (c.lambda_video * vl + c.lambda_action * (ww * wrist + hw * hand) / (ww + hw)).mean()

    def sampling_noise_shapes(self, batch_size=1):
        c = self.config
        spatial = getattr(c, "video_vae_spatial_compression", 16)
        temporal = getattr(c, "video_vae_temporal_compression", 4)
        return (
            (batch_size, c.action_horizon, c.generation_action_dim),
            (
                batch_size,
                c.vae_config["z_dim"],
                1 + (c.video_num_frames - 1) // temporal,
                c.video_height // spatial,
                c.video_width // spatial,
            ),
        )

    @torch.no_grad()
    def sample_joint(
        self,
        *,
        current_rgb,
        input_ids,
        attention_mask,
        faas_state=None,
        faas_state_valid_mask=None,
        action_valid_mask,
        hand_type_id=None,
        generator=None,
        num_inference_timesteps=None,
        initial_action_noise=None,
        initial_video_noise=None,
        velocity_cache=True,
    ):
        c = self.config
        b = len(input_ids)
        current = self._video(current_rgb)
        context, mask = self._context(input_ids, attention_mask, faas_state, faas_state_valid_mask)
        ashape = (b, c.action_horizon, c.generation_action_dim)
        vshape = (b, current.shape[1], 1 + (c.video_num_frames - 1) // 4, *current.shape[-2:])
        valid = action_valid_mask.to(self.device, torch.bool)
        if valid.shape != ashape:
            raise ValueError("Expected generation-space action_valid_mask [B,32,82]")
        action = (
            noise(ashape, self.device, torch.float32, generator)
            if initial_action_noise is None
            else initial_action_noise.to(self.device, torch.float32).clone()
        )
        video = (
            noise(vshape, self.device, current.dtype, generator)
            if initial_video_noise is None
            else initial_video_noise.to(current).clone()
        )
        if action.shape != ashape or video.shape != vshape:
            raise ValueError("Unexpected dimensions of initial action/video noise")
        inactive_noise = action.clone()
        video[:, :, :1] = current
        steps = (
            c.num_inference_timesteps if num_inference_timesteps is None else num_inference_timesteps
        )
        if steps <= 0:
            raise ValueError("Expected positive inference step count")
        vs, act = sigmas(steps, c.shift_video, self.device), sigmas(steps, c.shift_action, self.device)
        options = getattr(c, "inference_velocity_cache", {})
        threshold = options.get("cosine_threshold", 0.99)
        max_reuses = options.get("max_consecutive_reuses", 3)
        latest = None
        reuse = 0
        for i in range(steps):
            if reuse:
                vp, ap = latest
                reuse -= 1
            else:
                vp, ap = self.predict_velocity(
                    video, action, (vs[i] * 1000).expand(b), (act[i] * 1000).expand(b), context, mask
                )
                if velocity_cache and i + 1 < steps:
                    if latest is not None and stable_velocity(latest, (vp, ap), threshold):
                        reuse = max_reuses
                    latest = (vp.clone(), ap.clone())
            video = video + vp * (vs[i + 1] - vs[i]).to(video)
            video[:, :, :1] = current
            action = torch.where(
                valid, action + ap * (act[i + 1] - act[i]).to(action), inactive_noise * act[i + 1]
            )
        active = valid[..., 18:].reshape(b, c.action_horizon, 2, 32).all(-1)
        latent = action[..., 18:].reshape(b, c.action_horizon, 2, 32)
        if getattr(c, "benchmark", None):
            hands = self.action_codec.transform(latent, active, c.benchmark, hand_type_id, decode=True)
        else:
            raw = latent * self.action_codec.latent_scale + self.action_codec.latent_mean
            hands = self.action_codec.decode("human", raw)
            hands = torch.where(active[..., None, None], hands, 0.0)
        return Sample(action, video, hands, active)
