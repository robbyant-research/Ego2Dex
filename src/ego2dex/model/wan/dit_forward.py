# Vendored from OpenWAM 7c5861e45cfe1339a0323f0e0b03a3316c37971c; Apache-2.0.
# Adapted for Ego2Dex joint video/action modeling. See LICENSE.openwam and wan/NOTICE.
"""Wan timestep modulation, including the clean first-frame time and deduplication."""

from __future__ import annotations
from typing import Tuple
import torch
from torch import Tensor
from .dit import sinusoidal_embedding_1d


def build_time_modulation(
    dit,
    timestep,
    latents,
    *,
    patch_size,
    fuse_vae_embedding_in_latents: bool,
    force_per_token_t_mod: bool,
    num_clean_prefix_frames: int,
    zero_clean_prefix_t_mod: bool,
    has_first_frame_latents: bool,
    deduplicate: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Build ``(time_embed, time_modulation)`` for ``prepare``. TI2V uses
    per-token t=0 on the clean prefix; ``force_per_token_t_mod`` broadcasts a
    single (B,) embedding to (B, L, dim); else the plain (B,) path.

    ``deduplicate`` computes TI2V's two MLPs on one zero timestep and the
    B sample timesteps before broadcasting. It preserves the public token
    shapes and timestep rounding; reduced-precision gradient reductions may
    differ because repeated tokens are summed before the MLP backward.
    """
    if dit.seperated_timestep and fuse_vae_embedding_in_latents:
        batch_size = latents.shape[0]
        num_clean = max(num_clean_prefix_frames, 1)
        f_lat = latents.shape[2]
        tokens_per_frame = latents.shape[3] * latents.shape[4] // (patch_size[1] * patch_size[2])
        if deduplicate:
            sample_timesteps = torch.ones(
                batch_size, dtype=latents.dtype, device=latents.device
            ) * timestep.view(batch_size)
            distinct_timesteps = torch.cat((torch.zeros_like(sample_timesteps[:1]), sample_timesteps))
            time_sinusoid = sinusoidal_embedding_1d(dit.freq_dim, distinct_timesteps)
            distinct_embed = dit.time_embedding(time_sinusoid.to(latents.dtype))
            distinct_modulation = dit.time_projection(distinct_embed).unflatten(1, (6, dit.dim))
            clean_tokens = min(num_clean, f_lat) * tokens_per_frame
            noisy_tokens = f_lat * tokens_per_frame - clean_tokens
            time_embed = torch.cat(
                (
                    distinct_embed[:1].unsqueeze(1).expand(batch_size, clean_tokens, -1),
                    distinct_embed[1:].unsqueeze(1).expand(batch_size, noisy_tokens, -1),
                ),
                dim=1,
            )
            time_modulation = torch.cat(
                (
                    distinct_modulation[:1].unsqueeze(1).expand(batch_size, clean_tokens, -1, -1),
                    distinct_modulation[1:].unsqueeze(1).expand(batch_size, noisy_tokens, -1, -1),
                ),
                dim=1,
            )
        else:
            token_timesteps = torch.ones(
                batch_size, f_lat, tokens_per_frame, dtype=latents.dtype, device=latents.device
            ) * timestep.view(batch_size, 1, 1)
            token_timesteps[:, :num_clean, :] = 0
            token_timesteps = token_timesteps.reshape(batch_size, -1)
            time_sinusoid = sinusoidal_embedding_1d(dit.freq_dim, token_timesteps.reshape(-1))
            time_embed = dit.time_embedding(time_sinusoid.to(latents.dtype)).reshape(
                batch_size, -1, dit.dim
            )
            time_modulation = dit.time_projection(time_embed).unflatten(2, (6, dit.dim))
    elif force_per_token_t_mod:
        batch_size = latents.shape[0]
        f_lat = latents.shape[2]
        tokens_per_frame = latents.shape[3] * latents.shape[4] // (patch_size[1] * patch_size[2])
        L = f_lat * tokens_per_frame
        time_embed_base = dit.time_embedding(
            sinusoidal_embedding_1d(dit.freq_dim, timestep).to(latents.dtype)
        )
        time_embed = time_embed_base.unsqueeze(1).expand(batch_size, L, -1).contiguous()
        has_clean_ref = num_clean_prefix_frames > 0 or has_first_frame_latents
        if zero_clean_prefix_t_mod and has_clean_ref:
            num_clean = max(num_clean_prefix_frames, 1)
            zero_ts = torch.zeros_like(timestep)
            time_embed_zero = dit.time_embedding(
                sinusoidal_embedding_1d(dit.freq_dim, zero_ts).to(latents.dtype)
            )
            time_embed = time_embed.view(batch_size, f_lat, tokens_per_frame, -1)
            time_embed[:, :num_clean] = time_embed_zero.view(batch_size, 1, 1, -1)
            time_embed = time_embed.reshape(batch_size, L, -1)
        time_modulation = dit.time_projection(time_embed).unflatten(2, (6, dit.dim))
    else:
        time_embed = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        time_modulation = dit.time_projection(time_embed).unflatten(1, (6, dit.dim))
    return (time_embed, time_modulation)
