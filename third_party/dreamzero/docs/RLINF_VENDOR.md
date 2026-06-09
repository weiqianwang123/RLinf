# Vendored RLinf for DreamZero

This repository vendors RLinf under:

```text
third_party/RLinf
```

The vendored tree is copied from:

```text
https://github.com/RLinf/RLinf.git
```

RLinf is Apache-2.0 licensed; keep `third_party/RLinf/LICENSE` with the copied
source. The `.git` directory is intentionally not vendored.

## Local Cluster Patch

The vendored tree keeps RLinf's DreamZero training path intact, with one cluster
compatibility patch for `md_ai_kit` jobs: RLinf's `NodeProbe` and global manager
actors use `num_cpus=0`. These actors are scheduler/control actors, not training
workers, and this avoids Ray `NodeAffinitySchedulingStrategy` failures when the
outer `md_ai_kit` shell task owns the job resources.
For `cluster.num_nodes=1`, `NodeProbe` also probes only the current driver node
instead of every alive node in the outer Ray cluster.

## Why Vendor RLinf

RLinf provides a refactored DreamZero SFT pipeline with its own:

- DreamZero policy wrapper
- DreamZero data transforms and DROID dataloader
- Wan VAE / CausalWanModel training patches
- FSDP2 SFT runner and checkpointing path

The integration keeps RLinf source intact and adds only local glue:

```text
configs/rlinf/droid_sft_dreamzero_5b_gb16_5k.yaml
scripts/train/rlinf_dreamzero_wan22_sft.sh
jobs/cluster_train_rlinf_wan22_5b_droid_gb16_5k.yaml
jobs/cluster_train_rlinf_wan22_5b_droid_full100_compare.yaml
requirements-rlinf-dreamzero-runtime.txt
```

## 100-Step RLinf vs Local FSDP Compare

Use this job when comparing RLinf's FSDP2 DreamZero path against the local
DreamZero FSDP 100-step job:

```text
jobs/cluster_train_rlinf_wan22_5b_droid_full100_compare.yaml
```

It matches the local 100-step resource shape:

```text
cluster: baidu_a800
num_gpus: 4
micro_batch_size: 1
global_batch_size: 4
max_steps: 100
```

The compare job sets `SAVE_INTERVAL=-1` and `RLINF_SAVE_FULL_MODEL_WEIGHTS=false`
so checkpoint save does not distort training step time or peak memory.
It uses the `pyav` video backend because the current Baidu A800 image does not
ship the FFmpeg shared libraries needed by `torchcodec`.

Run:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_rlinf_wan22_5b_droid_full100_compare.yaml --schedule
```

Compare it with:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_wan22_full_fsdp_100.yaml --schedule
```

## 5B DROID 5K SFT Job

The cluster job uses:

```text
cluster: baidu_a800
num_gpus: 8
micro_batch_size: 1
global_batch_size: 16
max_steps: 5000
FSDP: RLinf FSDP2
activation checkpointing: enabled by RLinf
CPU offload: disabled
video backend: pyav
```

Run:

```bash
md_ai_kit submit md_dream/dreamzero/jobs/cluster_train_rlinf_wan22_5b_droid_gb16_5k.yaml --schedule
```

## NAS Paths

The job expects:

```text
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/Wan2.2-TI2V-5B
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/Wan2.1-I2V-14B-480P
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/umt5-xxl
/data/nas_ray/project/rx/dataset/droid_lerobot
```

It writes metadata and outputs to:

```text
/data/nas_ray/home/robin_wang/dream-zero/metadata/droid_oxe_metadata.json
/data/nas_ray/home/robin_wang/dream-zero/checkpoints/rlinf_dreamzero_wan22_5b_droid_gb16_5k
```

If the metadata JSON does not exist, the wrapper generates it once with RLinf's
`toolkits/lerobot/generate_dreamzero_metadata.py`.
The wrapper also repairs DROID video metadata resolution order to DreamZero's
`[width, height]` convention when an older generated metadata file already
exists on NAS.
