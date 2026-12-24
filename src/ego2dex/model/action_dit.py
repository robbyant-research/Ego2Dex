# Vendored from OpenWAM 7c5861e45cfe1339a0323f0e0b03a3316c37971c; Apache-2.0.
# Adapted for Ego2Dex joint video/action modeling. See LICENSE.openwam and wan/NOTICE.
from typing import Optional, Tuple
import torch
import torch.nn as nn
from einops import rearrange
from .action_components import RMSNorm, get_attention_fn, precompute_freqs_cis_1d, rope_apply_1d


class ActionSelfAttention(nn.Module):
    """Project action queries, keys and values to the video attention width.

    The output projection maps the attended tokens back to the action width.
    Passing rotary frequencies applies 1D RoPE to action queries and keys.
    """

    def __init__(self, hidden_dim: int, num_heads: int, attn_head_dim: int, eps: float = 1e-06):
        super().__init__()
        if attn_head_dim <= 0:
            raise ValueError(f"attn_head_dim must be > 0, got {attn_head_dim}")
        if attn_head_dim % 2 != 0:
            raise ValueError(f"attn_head_dim must be even for RoPE, got {attn_head_dim}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = num_heads * attn_head_dim
        self.q = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.v = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, hidden_dim)
        self.norm_q = RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = RMSNorm(self.attn_hidden_dim, eps=eps)

    def forward(self, x, freqs: Optional[torch.Tensor] = None):
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)
        if freqs is not None:
            q = rope_apply_1d(q, freqs)
            k = rope_apply_1d(k, freqs)
        x = get_attention_fn()(q, k, v)
        x = rearrange(x, "b n s d -> b s (n d)", n=self.num_heads)
        return self.o(x)


class BridgeCrossAttention(nn.Module):
    """Cross-attention from action tokens to video DiT features.

    The bridge that transfers dynamics information from the video stream
    to the action stream in the cross_attn variant. Q is projected from
    the action ``hidden_dim``, K/V are projected from the video
    ``kv_hidden_dim`` (which may differ from the action stream's hidden
    dim — both are flattened into the shared
    ``num_heads * attn_head_dim`` attention space). Inspired by CoVAR's
    Bridge Attention and mimic-video's cross-attention to intermediate
    video features.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_head_dim: int,
        eps: float = 1e-06,
        kv_hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        kv_hidden_dim = kv_hidden_dim if kv_hidden_dim is not None else hidden_dim
        self.hidden_dim = hidden_dim
        self.kv_hidden_dim = kv_hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.attn_hidden_dim = num_heads * attn_head_dim
        self.q = nn.Linear(hidden_dim, self.attn_hidden_dim)
        self.k = nn.Linear(kv_hidden_dim, self.attn_hidden_dim)
        self.v = nn.Linear(kv_hidden_dim, self.attn_hidden_dim)
        self.o = nn.Linear(self.attn_hidden_dim, hidden_dim)
        self.norm_q = RMSNorm(self.attn_hidden_dim, eps=eps)
        self.norm_k = RMSNorm(self.attn_hidden_dim, eps=eps)

    def forward(
        self, x_action: torch.Tensor, x_video: torch.Tensor, ctx_mask: Optional[torch.Tensor] = None
    ):
        q = self.norm_q(self.q(x_action))
        k = self.norm_k(self.k(x_video))
        v = self.v(x_video)
        q = rearrange(q, "b s (n d) -> b n s d", n=self.num_heads)
        k = rearrange(k, "b s (n d) -> b n s d", n=self.num_heads)
        v = rearrange(v, "b s (n d) -> b n s d", n=self.num_heads)
        if ctx_mask is None:
            x = get_attention_fn()(q, k, v)
        else:
            if ctx_mask.dim() == 3:
                ctx_mask = ctx_mask.unsqueeze(1)
            x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=ctx_mask)
        x = rearrange(x, "b n s d -> b s (n d)", n=self.num_heads)
        return self.o(x)


class SelfAttnActionDiTBlock(nn.Module):
    """Action branch of a joint video and action transformer block.

    OpenWAMJointBlock combines the two branches' queries, keys and values.
    The action branch then attends to its conditioning tokens and runs its
    feed-forward network.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        attn_head_dim: int,
        ffn_dim: int,
        kv_hidden_dim: int,
        eps: float = 1e-06,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attn_head_dim = attn_head_dim
        self.self_attn = ActionSelfAttention(hidden_dim, num_heads, attn_head_dim, eps)
        self.cross_attn = BridgeCrossAttention(
            hidden_dim, num_heads, attn_head_dim, eps, kv_hidden_dim=kv_hidden_dim
        )
        self.self_attn_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.context_attn_norm = nn.LayerNorm(hidden_dim, eps=eps)
        self.ffn_norm = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, hidden_dim)
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)

    def gate(self, x: torch.Tensor, gate: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return x + gate * residual

    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor],
        t_mod: torch.Tensor,
        freqs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run action self-attention, context attention and the feed-forward layer."""
        chunks = (self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks
        attn_input = self.self_attn_norm(x) * (1 + scale_msa) + shift_msa
        x = self.gate(x, gate_msa, self.self_attn(attn_input, freqs=freqs))
        if context is not None:
            x = x + self.cross_attn(self.context_attn_norm(x), context)
        mlp_input = self.ffn_norm(x) * (1 + scale_mlp) + shift_mlp
        x = self.gate(x, gate_mlp, self.ffn(mlp_input))
        return x


class ActionDiT(nn.Module):
    def __init__(
        self,
        action_dim: int,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        num_layers: int,
        video_dim: int,
        bridge_layers: Tuple[int, ...],
        variant: str = "joint_cross_attn",
        attn_head_dim: Optional[int] = None,
        text_dim: int = 4096,
        freq_dim: int = 256,
        max_action_len: int = 1024,
        eps: float = 1e-06,
        shift_action: Optional[float] = None,
    ):
        super().__init__()
        if variant != "joint_self_attn":
            raise ValueError("Ego2Dex supports the joint_self_attn backbone only")
        if len(bridge_layers) != num_layers:
            raise ValueError(
                f"bridge_layers ({len(bridge_layers)}) must equal num_layers ({num_layers}). Each action block connects to exactly one video DiT layer."
            )
        if attn_head_dim is None:
            attn_head_dim = dim // num_heads
            if attn_head_dim * num_heads != dim:
                raise ValueError(
                    f"Cannot infer attn_head_dim from dim ({dim}) / num_heads ({num_heads}); specify attn_head_dim explicitly."
                )
        if attn_head_dim <= 0 or attn_head_dim % 2 != 0:
            raise ValueError(f"attn_head_dim must be a positive even int, got {attn_head_dim}")
        self.action_dim = action_dim
        self.dim = dim
        self._head_dim = attn_head_dim
        self._num_heads = num_heads
        self._num_layers = num_layers
        self._shift_action = None if shift_action is None else float(shift_action)
        self.freq_dim = freq_dim
        self.max_action_len = max_action_len
        self._bridge_layers = tuple(bridge_layers)
        self.variant = variant
        self.text_dim = int(text_dim)
        from .action_components import TimestepEmbedding, TimestepModulation

        self.action_encoder = nn.Linear(action_dim, dim)
        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        self.freqs = precompute_freqs_cis_1d(attn_head_dim, max_action_len)
        self.time_embedding = TimestepEmbedding(freq_dim, dim)
        t_mod_params = 6
        self.t_mod_params = t_mod_params
        self.time_projection = TimestepModulation(dim, t_mod_params)
        self.blocks = nn.ModuleList(
            [
                SelfAttnActionDiTBlock(
                    dim, num_heads, attn_head_dim, ffn_dim, kv_hidden_dim=dim, eps=eps
                )
                for _ in range(num_layers)
            ]
        )
        self.action_decoder = nn.Linear(dim, action_dim)

    def _sync_rope_freqs_device(self) -> None:
        if not isinstance(getattr(self, "freqs", None), torch.Tensor):
            return
        ref = next(self.parameters(), None)
        if ref is not None and self.freqs.device != ref.device:
            self.freqs = self.freqs.to(device=ref.device)

    def _apply(self, fn, recurse=True):
        module = super()._apply(fn, recurse=recurse)
        self._sync_rope_freqs_device()
        return module

    @property
    def uses_proprioception(self) -> bool:
        return False

    @property
    def num_heads(self) -> int:
        return self._num_heads

    @property
    def head_dim(self) -> int:
        return self._head_dim

    @property
    def num_layers(self) -> int:
        return self._num_layers

    def _get_rope_freqs(self, seq_len: int) -> torch.Tensor:
        if seq_len > self.freqs.shape[0]:
            raise ValueError(
                f"Action sequence length {seq_len} exceeds precomputed RoPE cache length {self.freqs.shape[0]}; increase ``max_action_len``."
            )
        return self.freqs[:seq_len]
