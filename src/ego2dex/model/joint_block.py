# Vendored from OpenWAM 7c5861e45cfe1339a0323f0e0b03a3316c37971c; Apache-2.0.
# Adapted for Ego2Dex joint video/action modeling. See LICENSE.openwam and wan/NOTICE.
"""FSDP-callable Alpha joint layer, algebraically matching the upstream MoT driver."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from .action_components import rope_apply_1d
from .wan.dit import modulate, rope_apply


def build_joint_attention_mask(video_length, action_length, first_frame_tokens, device):
    """Alpha mutual attention; clean first-frame queries cannot read future/action."""
    mask = torch.ones(
        video_length + action_length, video_length + action_length, dtype=torch.bool, device=device
    )
    mask[:first_frame_tokens, first_frame_tokens:] = False
    return mask


def _split_joint_attention(query, key, value, first_frame_tokens):
    """Exact mask decomposition in real arithmetic; inputs are [B, H, L, D].

    Clean-frame queries see only clean-frame keys. Remaining video and action
    queries see every key. Keeping this helper backend-neutral permits CPU
    forward/gradient checks against the explicit boolean mask.
    """
    if not 0 <= first_frame_tokens <= query.shape[-2]:
        raise ValueError("first_frame_tokens must lie within the joint sequence")
    if first_frame_tokens == 0 or first_frame_tokens == query.shape[-2]:
        return F.scaled_dot_product_attention(query, key, value, dropout_p=0.0)
    prefix = F.scaled_dot_product_attention(
        query[:, :, :first_frame_tokens],
        key[:, :, :first_frame_tokens],
        value[:, :, :first_frame_tokens],
        dropout_p=0.0,
    )
    suffix = F.scaled_dot_product_attention(query[:, :, first_frame_tokens:], key, value, dropout_p=0.0)
    return torch.cat((prefix, suffix), dim=-2)


def joint_attention(
    query, key, value, joint_mask, *, attention_backend="sdpa", first_frame_tokens=None
):
    """Run joint attention, with an opt-in, CUDA-only Flash implementation.

    The Flash path requires the canonical mask returned by
    ``build_joint_attention_mask`` with the configured ``first_frame_tokens``.
    It checks metadata only: reading mask values inside every layer would add
    device synchronization. Arbitrary masks must use the default SDPA path.
    Cross-attention is independent and retains its original masked dispatch.
    """
    if attention_backend == "sdpa":
        return F.scaled_dot_product_attention(query, key, value, attn_mask=joint_mask)
    if attention_backend != "flash":
        raise ValueError(f"Unsupported joint attention backend: {attention_backend!r}")
    if first_frame_tokens is None:
        raise ValueError("Flash joint attention requires first_frame_tokens")
    if joint_mask.dtype != torch.bool or joint_mask.shape != (query.shape[-2], key.shape[-2]):
        raise ValueError("Flash joint attention requires a canonical square boolean joint mask")
    if query.device.type != "cuda":
        raise RuntimeError("Flash joint attention requires CUDA; use attention_backend='sdpa' on CPU")
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return _split_joint_attention(query, key, value, first_frame_tokens)


class OpenWAMJointBlock(nn.Module):
    """The sole registered owner of one video block and its action expert."""

    def __init__(self, video, action):
        super().__init__()
        self.video, self.action = (video, action)
        self.num_heads = video.num_heads
        self.attention_backend = "sdpa"
        self.first_frame_tokens = None
        if (
            action.num_heads != self.num_heads
            or action.attn_head_dim * self.num_heads != video.self_attn.q.out_features
        ):
            raise ValueError("Video/action joint attention geometries differ")

    def forward(self, vx, ax, vt, at, vcontext, acontext, context_mask, vfreqs, afreqs, joint_mask):
        vb, ab = (self.video, self.action)
        vs, vc, vg, vms, vmc, vmg = (vb.modulation.to(vt) + vt).chunk(6, dim=2)
        vs, vc, vg, vms, vmc, vmg = (t.squeeze(2) for t in (vs, vc, vg, vms, vmc, vmg))
        ash, asc, ag, ams, amc, amg = (ab.modulation.to(at) + at).chunk(6, dim=1)
        vi = modulate(vb.norm1(vx), vs, vc)
        ai = ab.self_attn_norm(ax) * (1 + asc) + ash
        vsa, asa = (vb.self_attn, ab.self_attn)
        vq = rope_apply(vsa.norm_q(vsa.q(vi)), vfreqs, self.num_heads)
        vk = rope_apply(vsa.norm_k(vsa.k(vi)), vfreqs, self.num_heads)
        vv = vsa.v(vi)

        def action_rope(x):
            b, s, _ = x.shape
            x = x.reshape(b, s, self.num_heads, -1).transpose(1, 2)
            return rope_apply_1d(x, afreqs).transpose(1, 2).flatten(2)

        aq, ak = (action_rope(asa.norm_q(asa.q(ai))), action_rope(asa.norm_k(asa.k(ai))))
        av = asa.v(ai)
        if vq.dtype != aq.dtype:
            raise RuntimeError(f"Joint stream dtype mismatch: {vq.dtype} vs {aq.dtype}")

        def split_heads(x):
            return x.reshape(x.shape[0], x.shape[1], self.num_heads, -1).transpose(1, 2)

        if self.attention_backend == "flash" and self.first_frame_tokens is not None:
            if not 0 <= self.first_frame_tokens <= vx.shape[1]:
                raise ValueError("first_frame_tokens must lie within the video sequence")
        mixed = joint_attention(
            split_heads(torch.cat((vq, aq), 1)),
            split_heads(torch.cat((vk, ak), 1)),
            split_heads(torch.cat((vv, av), 1)),
            joint_mask,
            attention_backend=self.attention_backend,
            first_frame_tokens=self.first_frame_tokens,
        )
        mixed = mixed.transpose(1, 2).flatten(2)
        vo, ao = mixed.split((vx.shape[1], ax.shape[1]), dim=1)
        vx = vb.gate(vx, vg, vsa.o(vo.contiguous()))
        vmask = context_mask[:, None, None, :]
        vx = vx + vb.cross_attn(vb.norm3(vx), vcontext, ctx_mask=vmask)
        vx = vb.gate(vx, vmg, vb.ffn(modulate(vb.norm2(vx), vms, vmc)))
        ax = ab.gate(ax, ag, asa.o(ao.contiguous()))
        ax = ax + ab.cross_attn(
            ab.context_attn_norm(ax),
            acontext,
            ctx_mask=context_mask[:, None, :].expand(-1, ax.shape[1], -1),
        )
        ax = ab.gate(ax, amg, ab.ffn(ab.ffn_norm(ax) * (1 + amc) + ams))
        return (vx, ax)
