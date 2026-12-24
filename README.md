<p align="center">
  <img src="docs/assets/logo.png" alt="Ego2Dex" width="380">
</p>

<h1 align="center">Learning Dexterous Manipulation through Shared Human–Robot Hand Latents</h1>

<p align="center">
  <a href="https://robbyant-research.github.io/Ego2Dex"><img alt="Project website" src="https://img.shields.io/badge/Project-Website-blue"></a>
  <a href="https://arxiv.org/abs/2612.39252v1"><img alt="Paper on arXiv" src="https://img.shields.io/badge/arXiv-Paper-B31B1B?logo=arxiv&amp;logoColor=white"></a>
  <img alt="Code on GitHub" src="https://img.shields.io/badge/GitHub-Code-181717?logo=github&amp;logoColor=white">
  <img alt="Models on Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface&amp;logoColor=white">
</p>

<p align="center">
  <a href="docs/assets/teaser.webp"><img src="docs/assets/teaser.webp" alt="Figure 1. Human and robot hand poses share a latent space for egocentric pretraining and dexterous robot control." width="100%"></a>
</p>

**Ego2Dex** uses egocentric human demonstrations to pretrain a world–action model for dexterous manipulation. An Articulation VAE maps human hand keypoints and robot joint angles into a shared 32-dimensional space. The model predicts future visual latents, wrist motion, and hand latents. Each robot hand has its own decoder that converts hand latents into joint targets.

This repository provides code for post-training and evaluating robot policies on DexJoCo, Bench2Dex, and BiDex-100. It also includes tools for [hand retargeting and Articulation VAE training](./docs/articulation.md).

[Installation](#installation) · [Checkpoints](#checkpoints) · [Training data](#training-data) · [Post-training](#post-train-a-policy) · [Evaluation](#evaluate-in-simulation) · [Hand retargeting](#hand-retargeting-and-articulation) · [Citation](#citation)

## Simulation results

We compare two initializations for robot post-training. Both use the same frozen Articulation VAE.

- **Scratch** uses the Wan2.2-TI2V-5B video model and a randomly initialized action model. This is the hand-latent baseline labeled *None* in Table 3.
- **Ego** initializes both models from a checkpoint pretrained for 15,000 updates on egocentric human demonstrations.

The **Paper** columns show the original results. For **Reproduction**, we retrained all six policies with seed 42 and evaluated the final checkpoints on the benchmark revisions listed below. All scores are percentages.

| Benchmark and metric | Episodes per policy | Paper · Scratch | Paper · Ego | Reproduction · Scratch | Reproduction · Ego |
| --- | ---: | ---: | ---: | ---: | ---: |
| DexJoCo success (3-condition mean) | 4,950 | 51.5 ± 1.4 | 57.8 ± 1.0 | 50.1 ± 0.7 | 58.9 ± 0.5 |
| Bench2Dex success (4-condition mean) | 4,800 | 28.1 ± 1.0 | 32.7 ± 0.7 | 26.6 ± 0.8 | 32.5 ± 0.4 |
| BiDex-100 strict success | 10,600 | 27.16 | 31.31 | 27.98 | 31.33 |
| BiDex-100 progress | 10,600 | 41.34 | 47.12 | 41.53 | 47.51 |

For DexJoCo and Bench2Dex, ± denotes the sample standard deviation across three evaluation seeds. Both BiDex-100 metrics use the same episodes. See [results by condition and Bench2Dex version notes](#detailed-simulation-results).

## Installation

Use Linux and an NVIDIA GPU with native BF16 support for policy training and inference. The examples use Bash, Python 3.10, and a CUDA 12.8-compatible driver. For other CUDA versions, choose compatible [PyTorch and torchvision builds](https://pytorch.org/get-started/previous-versions/).

Clone the repository and run the following commands from its root.

```bash
git clone https://github.com/robbyant-research/Ego2Dex.git
cd Ego2Dex
```

Use an existing Python environment or create one with Conda or `venv`.

```bash
# Conda
conda create -n ego2dex -c conda-forge python=3.10 pip
conda activate ego2dex
```

```bash
# Alternatively, use venv
python3.10 -m venv .venv
source .venv/bin/activate
```

### Policy environment

The base installation is sufficient for training on Bench2Dex and serving policies for all three benchmarks.

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e . transformers==4.57.3
```

### Video decoding for DexJoCo and BiDex-100

Training on DexJoCo or BiDex-100 requires [TorchCodec](https://github.com/meta-pytorch/torchcodec/tree/v0.8.1#installing-torchcodec) and the FFmpeg shared libraries to decode MP4 videos. Bench2Dex reads images directly from HDF5.

For CPU decoding, use `conda install -c conda-forge ffmpeg=7` or install the system `ffmpeg` package on Ubuntu. We used FFmpeg 7.0.3.

```bash
python -m pip install torchcodec==0.8.1
python -c 'from torchcodec.decoders import VideoDecoder'
```

### Verify the installation

Check the GPU and command-line tools. Training and CUDA inference use PyTorch's built-in FlashAttention kernel by default. Only the trainer supports switching to `--attention sdpa`.

```bash
python -m ego2dex.training.train --help
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False), "BF16-capable CUDA device required"'
hf download --help
```

To run the CPU tests without datasets or checkpoints, use `python -m unittest discover -s tests`.

### Working directories

Set these paths in the policy shell. Adjust them if you already have local data or checkpoints.

```bash
export EGO2DEX_ROOT="$PWD"
export DATA="$EGO2DEX_ROOT/data" WEIGHTS="$EGO2DEX_ROOT/checkpoints" SIM="$EGO2DEX_ROOT/sim"
mkdir -p "$DATA" "$WEIGHTS" "$SIM"
```

## Checkpoints

**Ego2Dex weights are not yet public.** The examples assume local copies of the relevant checkpoints. You can run the CPU tests and inspect training samples without model weights.

| Goal | Required weights |
| --- | --- |
| Evaluate a policy | A benchmark-specific policy with its tokenizer, video VAE, Articulation VAE, and normalization statistics |
| Post-train with **Ego** | `$WEIGHTS/Ego2Dex-Ego-Pretrain`, which includes the Articulation VAE |
| Post-train with **Scratch** | `$WEIGHTS/Ego2Dex-Articulation-VAE` and `$WEIGHTS/Wan2.2-TI2V-5B` |

Each benchmark has its own **Reproduction · Ego** policy. To [evaluate a local policy](#evaluate-in-simulation), set `CHECKPOINT` to the directory containing its `config.json`. Bench2Dex also needs the [reference scenes and assets](#bench2dex-data).

For **Scratch**, download the Wan checkpoint with the revision used in our experiments.

```bash
hf download Wan-AI/Wan2.2-TI2V-5B --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e \
  --local-dir "$WEIGHTS/Wan2.2-TI2V-5B"
```

## Training data

Download only the data for your benchmark. Each example pins the dataset revision and reads one training sample with nine RGB frames and 32 actions.

### DexJoCo data

```bash
hf download DexJoCo/DexJoCo-Datasets-LeRobot --repo-type dataset \
  --revision 5a57c54e55dc5858dd9fb949c5f67c0c9716e6b3 --include 'dexjoco_lerobot_datasets/**' \
  --local-dir "$DATA/dexjoco"
python -m ego2dex.data --benchmark dexjoco --data-root "$DATA/dexjoco" \
  --task pinch_tongs --episodes-per-task 1
```

### Bench2Dex data

For the eight task–embodiment settings, download 400 main demonstrations and their 400 visual replays (about 128 GB), plus 20 GB of assets. Training uses the main demonstrations. Evaluation and optional statistics fitting also use replays.

```bash
python - <<'PYTHON'
import os
from huggingface_hub import snapshot_download
from ego2dex.evaluation.bench2dex.robot_schema import TASKS

snapshot_download(
    "Bench2Dex/teleopdata",
    repo_type="dataset",
    revision="513a4600d09216596e7cfd885f6b05a27d204107",
    allow_patterns=[f"dataset/{task}/replay-generalization/*.hdf5" for task in TASKS],
    local_dir=os.path.join(os.environ["DATA"], "bench2dex"),
)
PYTHON
hf download Bench2Dex/Assets --repo-type dataset --revision bf65215f844d1fca30750e4cc70d7266650abf0a \
  --local-dir "$DATA/bench2dex-assets"
python -m ego2dex.data --benchmark bench2dex --data-root "$DATA/bench2dex" \
  --assets "$DATA/bench2dex-assets" --task 21_condiment_box_loading --episodes-per-task 1
```

### BiDex-100 data

Use the LeRobot v2.1 release.

```bash
hf download Robbyant-Research/BiDex-100 --repo-type dataset \
  --revision ca846b94d51302387cc6a32e124b1e38834d1974 --include 'datasets/lerobotv21/**' \
  --local-dir "$DATA/bidex100"
python -m ego2dex.data --benchmark bidex100 --data-root "$DATA/bidex100" \
  --episodes-per-task 1
```

## Post-train a policy

Set `BENCH` and `INIT` below. This example uses eight GPUs, PyTorch FSDP2, and NCCL. The trainer accumulates gradients to reach the target global batch size.

| Benchmark | Demonstrations | Sampling | Global batch size | Updates |
| --- | ---: | --- | ---: | ---: |
| DexJoCo | 100 per task × 11 tasks | Equal weight per task | 256 | 30,000 |
| Bench2Dex | 50 per setting × 8 settings | Equal weight per setting | 256 | 20,000 |
| BiDex-100 | 8,080 across 106 tasks | Uniform over valid windows | 512 | 30,000 |

```bash
BENCH=dexjoco       # dexjoco, bench2dex, bidex100
INIT=ego            # scratch, ego
OUT="$EGO2DEX_ROOT/runs/$BENCH/$INIT"
case "$BENCH" in
  bench2dex) STEP=020000 ;;
  dexjoco|bidex100) STEP=030000 ;;
esac
CHECKPOINT="$OUT/step-$STEP/hf_ckpt"
EXTRA=()
if [[ "$BENCH" == bench2dex ]]; then EXTRA+=(--assets "$DATA/bench2dex-assets"); fi
if [[ "$INIT" == scratch ]]; then
  EXTRA+=(--foundation "$WEIGHTS/Wan2.2-TI2V-5B" --vae "$WEIGHTS/Ego2Dex-Articulation-VAE")
else
  EXTRA+=(--pretrained "$WEIGHTS/Ego2Dex-Ego-Pretrain")
fi
torchrun --standalone --nproc-per-node=8 -m ego2dex.training.train \
  --benchmark "$BENCH" --init "$INIT" --data-root "$DATA/$BENCH" \
  --output-dir "$OUT" --batch-size 4 "${EXTRA[@]}"
```

To save GPU memory, lower `--batch-size` or enable `--gradient-checkpointing`. For automatic accumulation, the global batch size must be divisible by the GPU count times the per-GPU batch size.

On BiDex-100, the paper used 16 GPUs. Our reproduction uses 8 GPUs and 16 accumulation steps to keep the global batch size at 512. This changes how training windows are distributed across GPUs.

Each run starts with a fresh AdamW optimizer and training seed 42. The learning rate increases linearly to 1e-4 over the first 5% of updates, then follows a cosine schedule down to 1e-6.

### Checkpointing and resuming

The trainer saves a checkpoint every 10,000 updates and at the end of training. Use a new output directory for each run.

- **Inference** uses the `hf_ckpt/` directory under `step-NNNNNN/`.
- **Resuming** also requires the adjacent `training/` directory, which stores the optimizer, random number generator states, and sampler position. Repeat the command with `--resume latest` or `--resume /path/to/step-NNNNNN`. Keep the training settings and GPU count unchanged.
- For a **two-update test**, add `--stop-after 2` to preserve the full learning-rate schedule. Set `CHECKPOINT="$OUT/step-000002/hf_ckpt"` to evaluate that checkpoint. Remove `--stop-after 2` when resuming.

### Bench2Dex normalization

Both initializations use the instructions in the main demonstrations and the same [packaged normalization statistics](./src/ego2dex/data/reference/bench2dex/). The trainer saves these statistics in `hf_ckpt/normalization.json`.

<details>
<summary>Refit the Bench2Dex statistics (optional)</summary>

This step requires the standalone Articulation VAE, even for an Ego run. The script reads each main recording (`episode_NNNNNN.hdf5`) and its visual replay (`episode_NNNNNN_1.hdf5`). All 400 pairs have matching joint positions, action targets, and valid windows. Fitting on the main recordings alone yields the same statistics up to rounding.

```bash
python -m ego2dex.data.fit_bench2dex --data-root "$DATA/bench2dex" \
  --assets "$DATA/bench2dex-assets" --vae-dir "$WEIGHTS/Ego2Dex-Articulation-VAE" \
  --output "$EGO2DEX_ROOT/bench2dex-stats"
```

The script writes wrist quantiles and hand-joint ranges to `physical.json`, and the mean and scale of each latent dimension to `latent.json`. To use these values in a new run, pass `--stats-dir "$EGO2DEX_ROOT/bench2dex-stats"` to the trainer.

</details>

## Evaluate in simulation

Run the policy server and simulator in separate environments on the same machine.

### Prepare the simulator

Install Git LFS and check out the revision for your benchmark. Set `BENCH` to match the policy you want to evaluate.

```bash
BENCH=dexjoco  # dexjoco, bench2dex, bidex100
git lfs install
case "$BENCH" in
  dexjoco)
    git clone https://github.com/brave-eai/dexjoco.git "$SIM/dexjoco"
    git -C "$SIM/dexjoco" checkout 8d23b0fab23b17a58c4b55f3942e17013aaf8267 ;;
  bench2dex)
    git clone https://github.com/Bench2Dex/Bench2Dex.git "$SIM/Bench2Dex"
    git -C "$SIM/Bench2Dex" checkout 322c437f11d082648ac04d5ac0bb1cc11f60d3ce ;;
  bidex100)
    git clone https://github.com/robbyant-research/BiDex-100.git "$SIM/BiDex-100"
    git -C "$SIM/BiDex-100" checkout 5d077559b0c648bd1c4f32261a8032785740cb01 ;;
esac
```

Follow the installation guide in the selected checkout.

- [DexJoCo](https://github.com/brave-eai/dexjoco/tree/8d23b0fab23b17a58c4b55f3942e17013aaf8267) uses the simulator environment in `environment-dexjoco.yaml`. Ego2Dex provides its own policy server.
- [Bench2Dex](https://github.com/Bench2Dex/Bench2Dex/tree/322c437f11d082648ac04d5ac0bb1cc11f60d3ce) uses Python 3.11, Isaac Sim 5.1, and Isaac Lab v2.3.2. The upstream controller imports [Pinocchio](https://pypi.org/project/pin/) and [dex-retargeting](https://pypi.org/project/dex-retargeting/). Check both from the Bench2Dex checkout with `python -c 'from teleop.arm_ik_controller import ArmIKController'` in the simulator environment.
- [BiDex-100](https://github.com/robbyant-research/BiDex-100/tree/5d077559b0c648bd1c4f32261a8032785740cb01) requires a one-time asset download and setup.

```bash
(cd "$SIM/BiDex-100" && bash scripts/download_release.sh assets "$DATA/bidex-assets" && \
  bash scripts/setup_assets_links.sh "$DATA/bidex-assets")
```

### Terminal 1 — Policy server

In the [policy environment](#policy-environment), use the `CHECKPOINT` set during [post-training](#post-train-a-policy) or point it to a [local policy](#checkpoints). If several servers share a checkpoint on network storage, copy it to local disk once per node to reduce startup time.

```bash
CUDA_VISIBLE_DEVICES=0 python -m ego2dex.evaluation.serve \
  --checkpoint "$CHECKPOINT" --port 8000
```

### Terminal 2 — Simulator

Once the server prints its benchmark and URL, activate the simulator environment in a second terminal. Run the following from the Ego2Dex root using the same [working directories](#working-directories).

```bash
export EGO2DEX_ROOT="$PWD"
export SIM="$EGO2DEX_ROOT/sim" DATA="$EGO2DEX_ROOT/data"
BENCH=dexjoco  # Match the server's benchmark.
RESULTS="$EGO2DEX_ROOT/results/$BENCH/$(date +%Y%m%d-%H%M%S)"
export PYTHONPATH="$EGO2DEX_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$BENCH" != bench2dex ]]; then export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl; fi
case "$BENCH" in
  dexjoco)
    python -m ego2dex.evaluation.dexjoco --sim-root "$SIM/dexjoco" \
      --url http://127.0.0.1:8000 --output "$RESULTS/episodes.jsonl" ;;
  bench2dex)
    python -m ego2dex.evaluation.bench2dex --root "$SIM/Bench2Dex" \
      --assets "$DATA/bench2dex-assets" --anchors "$DATA/bench2dex/dataset" \
      --policy-url http://127.0.0.1:8000 --output "$RESULTS" ;;
  bidex100)
    python -m ego2dex.evaluation.bidex100 --sim-root "$SIM/BiDex-100" \
      --url http://127.0.0.1:8000 --output "$RESULTS/episodes.jsonl" ;;
esac
```

For a **quick test**, add the options below to your simulator command before the closing `;;`. Use a fresh results directory for each run.

| Benchmark | Example options |
| --- | --- |
| DexJoCo | `--tasks pinch_tongs --conditions spatial --seeds 0 --episodes 1 --max-steps 32` |
| Bench2Dex | `--tasks 21_condiment_box_loading --conditions none --seeds 0 --episodes 1 --steps 32` |
| BiDex-100 | `--tasks Memory/uncover_red_cube --domains in_domain --seeds 0 --episodes 1 --max-steps 32` |

For parallel evaluation, use `--shard INDEX COUNT` with zero-based indices. Replace the timestamp in `RESULTS` with a shared run name for all shards of one checkpoint. Give each DexJoCo or BiDex-100 process its own file, such as `episodes-000.jsonl`. Bench2Dex writes one file per shard automatically.

### Aggregate results

In the simulator terminal, combine the episode files for one checkpoint. Use `--require-complete` for the full evaluation. Omit it for quick tests and partial runs.

```bash
python -m ego2dex.evaluation.summary --benchmark "$BENCH" --require-complete "$RESULTS"/episodes*.jsonl
```

### Evaluation protocols

- **DexJoCo** runs at 30 Hz. The controller requests a new action chunk every five steps, applies it after a three-step delay, and blends overlapping commands.
- **Bench2Dex** uses the overhead camera (`cam_overhead`) and executes the first 16 commands of each 32-step chunk at 20 Hz. The official `run_policy.py` loads the scenes and scores each episode.
- **BiDex-100** executes all 32 commands at 25 Hz.

For Bench2Dex, `--anchors` provides 50 reference scenes per setting for `none`, `cov_only`, and `inv_only`. These use main episodes 0–24 and `_1` replays 25–49. The `inv_cov` condition samples new scenes.

When running Bench2Dex on multiple GPUs, set each process's `CUDA_VISIBLE_DEVICES` to its assigned GPU and `BENCH2DEX_RENDERER_GPU` to that GPU's index in Isaac Sim. The cluster launcher for our reproduction runs specifies a custom Isaac Sim Kit file. The public adapter uses the upstream configuration by default. To override it, set `BENCH2DEX_KIT_EXPERIENCE` to a local Kit file.

## Hand retargeting and articulation

The [Articulation guide](./docs/articulation.md) explains how to encode and decode hand poses, retarget human keypoints to Sharpa, Allegro, Shadow, or Wuji hands, and train the VAE on your own data. It covers the `retarget` extra, input units, coordinate frames, and joint order.

## Detailed simulation results

For DexJoCo and Bench2Dex, we evaluate 50 episodes per task and condition for each of three seeds. We give equal weight to each task and condition within a seed.

### DexJoCo

Each policy ran 1,650 episodes per condition across 11 tasks (4,950 episodes in total). The first column lists the values accepted by `--conditions`.

| Evaluation condition | Paper · Scratch | Paper · Ego | Reproduction · Scratch | Reproduction · Ego |
| --- | ---: | ---: | ---: | ---: |
| `spatial` | 57.3 ± 1.9 | 63.7 ± 1.2 | 57.6 ± 1.3 | 65.6 ± 1.0 |
| `spatial+dynamics` | 55.8 ± 2.2 | 62.7 ± 0.8 | 54.1 ± 1.7 | 63.5 ± 0.6 |
| `spatial+appearance` | 41.5 ± 1.1 | 46.9 ± 1.0 | 38.7 ± 2.2 | 47.5 ± 0.5 |
| **Overall (3 conditions)** | **51.5 ± 1.4** | **57.8 ± 1.0** | **50.1 ± 0.7** | **58.9 ± 0.5** |

*Spatial* uses the upstream `rand_obj` configuration. *Spatial + Dynamics* adds dynamics randomization. *Spatial + Appearance* uses `rand_full` with the camera fixed at its training pose.

### Bench2Dex

Each policy ran 1,200 episodes per condition across eight task–embodiment settings (4,800 episodes in total).

| Evaluation condition | Paper · Scratch | Paper · Ego | Reproduction · Scratch | Reproduction · Ego |
| --- | ---: | ---: | ---: | ---: |
| `none` | 36.7 ± 0.8 | 41.3 ± 0.6 | 34.0 ± 1.8 | 40.3 ± 2.0 |
| `cov_only` | 24.3 ± 1.8 | 27.3 ± 1.1 | 24.3 ± 1.9 | 28.9 ± 1.1 |
| `inv_only` | 26.3 ± 2.0 | 32.2 ± 0.9 | 24.8 ± 2.3 | 31.2 ± 0.1 |
| `inv_cov` | 25.3 ± 0.9 | 29.9 ± 2.2 | 23.5 ± 1.3 | 29.6 ± 1.6 |
| **Overall (4 conditions)** | **28.1 ± 1.0** | **32.7 ± 0.7** | **26.6 ± 0.8** | **32.5 ± 0.4** |

The paper calls these conditions *Reference*, *Spatial*, *Visual*, and *Combined*, respectively.

**Version differences.** The public revision used for reproduction updates the task instructions, corrects object velocities in task 43, replaces one demonstration in task 76, and enforces a specific ball placement order when scoring task 27. The paper used an earlier revision.

### BiDex-100

Each cell reports **strict success rate (%) / mean progress (%)**. Strict success uses the simulator's final success flag. Progress measures the fraction of total subtask weight earned during the episode. An episode can reach 100% progress and still fail a final-state requirement.

| Evaluation split | Paper · Scratch | Paper · Ego | Reproduction · Scratch | Reproduction · Ego |
| --- | ---: | ---: | ---: | ---: |
| `in_domain` | 51.75 / 69.54 | 55.64 / 71.88 | 53.43 / 70.57 | 54.96 / 71.75 |
| `out_of_domain` | 2.57 / 13.14 | 6.98 / 22.36 | 2.53 / 12.48 | 7.70 / 23.28 |
| **Overall (2 splits)** | **27.16 / 41.34** | **31.31 / 47.12** | **27.98 / 41.53** | **31.33 / 47.51** |

Each split covers 106 tasks with 25 episodes per task per seed. The in-domain (ID) split uses seeds 0 and 1. The out-of-domain (OOD) split uses seeds 2 and 3. The splits contribute equally, with 5,300 episodes each and 10,600 per policy.

## License

The original Ego2Dex code is released under the [Apache License 2.0](./LICENSE). See [NOTICE](./NOTICE) for third-party code and attribution. Checkpoints, datasets, simulators, and robot assets retain their respective licenses.

## Citation

If you use Ego2Dex in your research, please cite [our paper](https://arxiv.org/abs/2612.39252v1).

```bibtex
@misc{fan2026ego2dex,
  title = {{Ego2Dex}: Learning Dexterous Manipulation through Shared Human-Robot Hand Latents},
  author = {Qingyu Fan and Yong Wang and Lei Zhou and Jinkun Hao and Tianyu Wang and
            Yanhong Zeng and Kecheng Zheng and Xing Zhu and Yujun Shen and Zuxuan Wu},
  year = {2026},
  eprint = {2612.39252},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.39252}
}
```
