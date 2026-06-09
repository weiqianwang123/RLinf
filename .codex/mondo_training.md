# Mondo DreamZero Native Training Notes

Last updated: 2026-06-09

## Intent

Use the previous Mondo DreamZero work as reference, but restart training on the
native DreamZero stack rather than the RLinf SFT wrapper.

Reference tree:

```text
/home/robin_wang/mondo-ai/md_dream/dreamzero
```

Current RLinf fork:

```text
/home/robin_wang/RLinf
```

Important distinction: the old DreamZero tree contains both native DreamZero
training scripts and vendored RLinf experiments. For the new baseline, treat
RLinf files as historical comparison material only unless explicitly requested.

TODO(agent): confirm where the new native DreamZero source of truth will live.
The existing cluster YAMLs clone `https://gitlab.mondorobotics.com/sysdev/aidev/mondo-ai.git`
at branch/sha `robin_wang/reproduce-dreamer`, not this RLinf fork.

## Native DreamZero Files To Reuse

Native Wan2.2 training entrypoints:

```text
scripts/train/droid_training_wan22.sh
scripts/train/droid_training_full_finetune_wan22.sh
scripts/train/droid_training_full_finetune_wan22_fsdp.sh
```

Native cluster jobs:

```text
jobs/cluster_train_wan22_smoke.yaml
jobs/cluster_train_wan22_full_zero2_nooffload_100.yaml
jobs/cluster_train_wan22_full_fsdp_100.yaml
jobs/cluster_train_wan22_full_fsdp2_noac_100.yaml
jobs/cluster_train_wan22_5b_base_full_droid_fsdp2_ac_gb16_5k.yaml
jobs/cluster_train_wan22_5b_base_full_droid_fsdp2_ac_100k.yaml
```

Hydra configs used by the native scripts:

```text
groot/vla/configs/data/dreamzero/droid_relative_wan22.yaml
groot/vla/configs/model/dreamzero/action_head/wan_flow_matching_action_tf_wan22.yaml
groot/vla/configs/model/dreamzero/transform/dreamzero_cotrain.yaml
```

Runtime preflight and deps:

```text
requirements-cluster-runtime.txt
scripts/cluster/verify_cluster_runtime.py
tests/test_fsdp_smoke_config.py
```

Background docs in the old tree:

```text
docs/WAN22_BACKBONE.md
docs/DATASET_TO_GEAR_AND_TRAIN.md
docs/DROID_CONVERSION.md
docs/RLINF_VENDOR.md
```

## Cluster Data And Weight Paths

These paths come from the existing `md_ai_kit` jobs. They were not visible from
the local Codex session, so rely on job-side preflight checks.

```text
WAN22_CKPT_DIR=/data/nas_ray/home/robin_wang/dream-zero/checkpoints/Wan2.2-TI2V-5B
IMAGE_ENCODER_DIR=/data/nas_ray/home/robin_wang/dream-zero/checkpoints/Wan2.1-I2V-14B-480P
TOKENIZER_DIR=/data/nas_ray/home/robin_wang/dream-zero/checkpoints/umt5-xxl
DROID_DATA_ROOT=/data/nas_ray/project/rx/dataset/droid_lerobot
FLASH_ATTN_WHEELHOUSE=/data/nas_ray/home/robin_wang/dream-zero/wheels/flash-attn
```

Expected Wan2.2 files:

```text
$WAN22_CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth
$WAN22_CKPT_DIR/Wan2.2_VAE.pth
$WAN22_CKPT_DIR/diffusion_pytorch_model.safetensors.index.json
$WAN22_CKPT_DIR/diffusion_pytorch_model-00001-of-00003.safetensors
$WAN22_CKPT_DIR/diffusion_pytorch_model-00002-of-00003.safetensors
$WAN22_CKPT_DIR/diffusion_pytorch_model-00003-of-00003.safetensors
```

Expected Wan2.1 CLIP file:

```text
$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
```

Historical 14B / RLinf paths that may be useful for comparison only:

```text
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/DreamZero-DROID
/data/nas_ray/home/robin_wang/dream-zero/metadata/droid_oxe_metadata.json
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/rlinf_dreamzero_wan22_5b_droid_gb16_5k
```

## Native Training Shape

The preferred native full fine-tune path is:

```bash
bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh
```

It launches:

```bash
python -m torch.distributed.run --nproc_per_node "$NUM_GPUS" --standalone \
  groot/vla/experiment/experiment.py
```

Core Hydra overrides:

```text
data=dreamzero/droid_relative_wan22
model=dreamzero/vla
model/dreamzero/action_head=wan_flow_matching_action_tf_wan22
model/dreamzero/transform=dreamzero_cotrain
train_architecture=full
num_frames=33
action_horizon=24
num_views=3
num_frame_per_block=2
num_action_per_block=24
num_state_per_block=1
image_resolution_height=160
image_resolution_width=320
max_chunk_size=4
bf16=true
tf32=true
save_lora_only=false
save_strategy=steps
save_steps=1000
```

Wan2.2-specific config facts:

- `wan_flow_matching_action_tf_wan22.yaml` sets `frame_seqlen: 50`.
- Wan2.2 uses `WanVideoVAE38`, `in_dim=48`, `out_dim=48`, `dim=3072`.
- Resolution is 160x320 (H x W) so VAE latent is 10x20 and patch tokens per
  frame are 50.
- `droid_relative_wan22.yaml` defaults `max_chunk_size: 5`, but the training
  scripts override it to `max_chunk_size=4`. Keep this override explicit.

## FSDP Settings

The native FSDP script defaults:

```text
NUM_GPUS=4
PER_DEVICE_BS=1
GLOBAL_BATCH_SIZE=NUM_GPUS * PER_DEVICE_BS
MAX_STEPS=200000
MAX_GRAD_NORM=1.0
DATASET_SHARD_SAMPLING_RATE=0.1
FSDP_VERSION=2
FSDP_ACTIVATION_CHECKPOINTING=true
DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING=false
DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING=false
DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING=false
FSDP_TRANSFORMER_LAYER_CLS=CausalWanAttentionBlock
FSDP_BACKWARD_PREFETCH=NO_PREFETCH
FSDP_USE_ORIG_PARAMS=true
FSDP_CPU_OFFLOAD=false
```

FSDP options constructed by the script:

```text
fsdp="full_shard auto_wrap"
fsdp_config="{fsdp_version:2,transformer_layer_cls_to_wrap:CausalWanAttentionBlock,state_dict_type:FULL_STATE_DICT,backward_prefetch:NO_PREFETCH,forward_prefetch:false,use_orig_params:true,sync_module_states:true,cpu_ram_efficient_loading:false,activation_checkpointing:true}"
```

The job YAMLs also set:

```text
FSDP_IGNORED_MODULES='action_head\.(text_encoder|image_encoder|vae)'
HF_HUB_OFFLINE=1
WANDB_MODE=offline
```

## Cluster Submit Flow

Submit jobs from the Mondo workspace path, not from the RLinf fork, unless the
job YAML is changed to clone a different repo.

Smoke LoRA Wan2.2 DROID job:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_smoke.yaml --schedule
```

Native full FSDP2 100-step smoke:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_full_fsdp_100.yaml --schedule
```

Native full FSDP2 100-step without activation checkpointing:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_full_fsdp2_noac_100.yaml --schedule
```

Native full DeepSpeed ZeRO-2 no-offload 100-step comparison:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_full_zero2_nooffload_100.yaml --schedule
```

Native full FSDP2 5K job, global batch 16:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_5b_base_full_droid_fsdp2_ac_gb16_5k.yaml --schedule
```

Native full FSDP2 100K job, global batch 128:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_5b_base_full_droid_fsdp2_ac_100k.yaml --schedule
```

Recommended progression for a fresh change:

1. Run the 100-step FSDP2 smoke.
2. If memory or speed looks wrong, compare no-AC and ZeRO-2 no-offload 100-step
   jobs.
3. Run the 5K job with `GLOBAL_BATCH_SIZE=16`.
4. Only then run the 100K job with `GLOBAL_BATCH_SIZE=128`.

## Job Preflight Pattern

The existing jobs all follow the same pattern:

1. Resolve `DREAMZERO_ROOT` from either `md_dream/dreamzero/groot` or `groot`.
2. Print all key env vars.
3. Check required checkpoint files and data dirs.
4. Install the repo with `python -m pip install -e . --no-deps`.
5. Install `requirements-cluster-runtime.txt`.
6. Run `python scripts/cluster/verify_cluster_runtime.py`.
7. Install `flash-attn` from `$FLASH_ATTN_WHEELHOUSE` with `--no-index`.
8. Call the native training script.

Keep this preflight block when making new job YAMLs. It catches most cluster
failures before GPU time is wasted.

## Output Directories

Existing native outputs:

```text
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_lora_smoke_100
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_fsdp2_ac_100
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_fsdp2_noac_100
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_finetune_zero2_nooffload_100
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_5b_base_full_fsdp2_ac_gb16_5k
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_5b_base_full_fsdp2_ac_100k
```

For concurrent experiments, use unique `OUTPUT_DIR` values instead of reusing
the long-run directory. For intended resume, keep the same `OUTPUT_DIR` and raise
`MAX_STEPS`.

## Local Checks Before Cluster Submit

From the native DreamZero repo:

```bash
python -m pytest tests/test_fsdp_smoke_config.py
```

When dependencies are available:

```bash
python scripts/cluster/verify_cluster_runtime.py
```

If only editing job YAMLs, inspect the final env block carefully:

```bash
rg -n "GLOBAL_BATCH_SIZE|MAX_STEPS|OUTPUT_DIR|FSDP_ACTIVATION_CHECKPOINTING|DATASET_SHARD_SAMPLING_RATE" jobs/<job>.yaml
```

## Native Vs RLinf Reminder

Native DreamZero:

- Uses `groot/vla/experiment/experiment.py`.
- Uses DreamZero's own Hydra configs under `groot/vla/configs`.
- Uses `torch.distributed.run`.
- Does not require RLinf metadata JSON generation.

RLinf historical path:

- Lives under `third_party/RLinf` in the old Mondo tree.
- Uses `scripts/train/rlinf_dreamzero_wan22_sft.sh`.
- Uses RLinf configs under `configs/rlinf`.
- Generates/uses `metadata/droid_oxe_metadata.json`.
- Was useful for throughput comparison, but is not the current native baseline.

