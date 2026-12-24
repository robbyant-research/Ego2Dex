"""Configuration shared by scratch and 15k-initialized robot policies."""

from copy import deepcopy
from pathlib import Path


WAN = dict(
    dim=3072,
    in_dim=48,
    out_dim=48,
    ffn_dim=14336,
    text_dim=4096,
    freq_dim=256,
    eps=1e-6,
    patch_size=[1, 2, 2],
    num_heads=24,
    num_layers=30,
    has_image_input=False,
    seperated_timestep=True,
    require_vae_embedding=False,
    require_clip_embedding=False,
    fuse_vae_embedding_in_latents=True,
)
TEXT = dict(
    vocab=256384,
    dim=4096,
    dim_attn=4096,
    dim_ffn=10240,
    num_heads=64,
    num_layers=24,
    num_buckets=32,
    shared_pos=False,
    dropout=0.1,
)


def checkpoint_member(root, name, *, directory=False):
    """Resolve a configured path inside a checkpoint. HF snapshots use file symlinks for blobs."""
    root = Path(root).resolve()
    relative = Path(name)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative checkpoint path, got {name!r}")
    path = root / relative
    parent = path if directory else path.parent
    if not parent.resolve().is_relative_to(root):
        raise ValueError(f"Checkpoint directory is outside the checkpoint root: {name!r}")
    return path


def robot_config(benchmark, articulation, source=None):
    if benchmark not in ("dexjoco", "bench2dex", "bidex100"):
        raise ValueError(f"Unknown robot benchmark {benchmark}")
    # Only the shared network geometry and diffusion numerics are inherited.
    common = dict(
        wan_config=WAN,
        text_encoder_config=TEXT,
        vae_config={"dim": 160, "z_dim": 48},
        action_horizon=32,
        video_num_frames=9,
        video_height=256,
        video_width=320,
        action_hidden_dim=1024,
        action_ffn_dim=4096,
        shift_video=5.0,
        shift_action=5.0,
        lambda_action=1.0,
        lambda_video=1.0,
        action_wrist_weight=0.5,
        action_latent_weight=0.5,
        num_inference_timesteps=10,
        initialization_seed=42,
    )
    cfg = {key: deepcopy((source or {}).get(key, value)) for key, value in common.items()}
    return dict(
        cfg,
        model_type="ego2dex",
        architectures=["Ego2DexPolicy"],
        benchmark=benchmark,
        articulation_vae=articulation,
        normalization_file="normalization.json",
        processor_config_file="processor_config.json",
        latent_action_target_domain="robot",
        hand_latent_representation="posterior_mean",
        conditioning_state_dim=82,
        conditioning_state_representation="faas32_native_q_v1",
        condition_on_state=True,
        state_encoder_training_enabled=True,
        generation_action_dim=82,
        action_layout=[
            "left_wrist_xyz_rot6d",
            "right_wrist_xyz_rot6d",
            "left_hand_latent",
            "right_hand_latent",
        ],
        action_time_offsets=list(range(32)),
        video_offsets=list(range(0, 33, 4)),
        action_mask_semantics="per_wrist_axis_and_complete_native_hand_at_each_timestep",
        rotation_6d="first_two_matrix_columns_in_column_order",
        wrist_reference="query_wrist_local_frame",
        attention_mask_mode="mutual",
        video_attention_mask_mode="first_frame_causal",
        diffusion_training_steps=1000,
        video_vae_family="Wan2.2-TI2V-5B",
        video_vae_variant="WanVideoVAE38",
        video_vae_spatial_compression=16,
        video_vae_temporal_compression=4,
        video_vae_posterior="mean",
        inference_velocity_cache=dict(cosine_threshold=0.99, max_consecutive_reuses=3),
    )
