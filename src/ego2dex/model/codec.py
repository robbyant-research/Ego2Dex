"""Bridge the policy's dense bilateral native commands to single canonical hands."""

import torch

from ego2dex.articulation import ArticulationVAE


BENCH_HANDS = ("sharpa", "allegro", "shadow", "wuji")


class PolicyCodec(ArticulationVAE):
    def __init__(self, config, stats):
        super().__init__(config)
        self.robot_profiles = config["robots"]
        self.adapters = config["input_adapters"]
        for hand, profile in self.robot_profiles.items():
            limits = torch.tensor(profile["limits"], dtype=torch.float32)
            self.register_buffer(hand + "_lower", limits[:, 0].clone())
            self.register_buffer(hand + "_upper", limits[:, 1].clone())
        signs = self.adapters["dexjoco"]["allegro"]["signs"]
        self.register_buffer(
            "side_signs", torch.tensor([signs["left"], signs["right"]], dtype=torch.float32)
        )
        for name in ("mean", "scale"):
            value = torch.tensor(stats[name], dtype=torch.float32)
            if (
                value.shape != (32,)
                or not value.isfinite().all()
                or (name == "scale" and (value <= 0).any())
            ):
                raise ValueError(f"Invalid 32-dimensional hand latent {name}")
            self.register_buffer("latent_" + name, value)
        self.requires_grad_(False).eval()

    def route(self, benchmark, ids, batch, device):
        if benchmark == "bench2dex":
            if ids is None:
                raise ValueError("Bench2Dex requires a hand_type_id for each sample.")
            ids = torch.as_tensor(ids, device=device).reshape(-1)
            if ids.shape != (batch,) or ((ids < 0) | (ids >= len(BENCH_HANDS))).any():
                raise ValueError("Invalid Bench2Dex hand_type_id")
            return [(hand, ids == i) for i, hand in enumerate(BENCH_HANDS)]
        hand = {"dexjoco": "allegro", "bidex100": "sharpa"}[benchmark]
        return [(hand, torch.ones(batch, dtype=torch.bool, device=device))]

    @torch.no_grad()
    def transform(self, x, active, benchmark, ids=None, *, decode=False):
        out = x.new_zeros((*active.shape, 27 if decode else 32), dtype=torch.float32)
        for hand, rows in self.route(benchmark, ids, len(x), x.device):
            if not rows.any():
                continue
            mask = active[rows]
            if not mask.any():
                continue
            n = len(self.robot_profiles[hand]["names"])
            adapter = self.adapters[benchmark][hand]
            signs = x.new_tensor([adapter["signs"][side] for side in ("left", "right")])
            offsets = adapter.get("offsets_rad", {})
            offset = x.new_tensor([offsets.get(side, [0.0] * n) for side in ("left", "right")])
            if decode:
                z = x[rows][mask] * self.latent_scale + self.latent_mean
                canonical = out.new_zeros((*mask.shape, n))
                canonical[mask] = self.decode(hand, z)
                native = torch.where(mask[..., None], (canonical - offset) * signs, 0.0)
                out[rows, ..., :n] = native
            else:
                q = (x[rows, ..., :n] * signs + offset)[mask].float()
                lo, hi = getattr(self, hand + "_lower"), getattr(self, hand + "_upper")
                clamped = q.clamp(lo, hi)
                tolerance = {"dexjoco": float("inf"), "bidex100": 1e-6, "bench2dex": 0.100001}[
                    benchmark
                ]
                if (clamped - q).abs().max() > tolerance:
                    raise ValueError(f"{hand} command exceeds its calibrated interval")
                z = self.encode(hand, clamped)
                hand_values = out[rows]
                hand_values[mask] = (z - self.latent_mean) / self.latent_scale
                out[rows] = hand_values
        return out

    def active_hands(self, native_mask, benchmark, ids):
        active = native_mask.new_zeros(native_mask.shape[:-1])
        for hand, rows in self.route(benchmark, ids, len(active), active.device):
            width = len(self.robot_profiles[hand]["names"])
            active[rows] = native_mask[rows, ..., :width].all(-1)
        return active
