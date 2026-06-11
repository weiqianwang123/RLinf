
# Kinder Motion2D DreamZero Notes

Last updated: 2026-06-09

## Scope

First implementation target is KinDER `Motion2D` only. Do not mix in other
KinDER domains yet.

Training data can use these three Motion2D variants together:

```text
kinder/Motion2D-p0-v0
kinder/Motion2D-p1-v0
kinder/Motion2D-p2-v0
```

Common model-facing representation for all three:

```text
Action dim: 5   # encode every action dimension from demonstrations
State dim: 9    # robot-only state, object state is not fed to the state encoder
Render shape: (750, 750, 3)
```

The full KinDER state dimension changes with the passage count:

```text
Motion2D-pN full_state_dim = 19 + 20 * N
```

Because p0/p1/p2 have different object counts, the DreamZero transform should
extract only the robot slice `full_state[:9]`. This gives a fixed state input
for all p0/p1/p2 episodes and avoids encoding target/obstacle/object state.

## Source Paths

KinDER source:

```text
/home/robin_wang/kindergarden
/home/robin_wang/kindergarden/src/kinder
```

Raw demonstrations:

```text
/home/robin_wang/kindergarden/demos/Motion2D-p0/<seed>/<timestamp>.p
/home/robin_wang/kindergarden/demos/Motion2D-p1/<seed>/<timestamp>.p
/home/robin_wang/kindergarden/demos/Motion2D-p2/<seed>/<timestamp>.p
```

Useful runtime env vars:

```bash
export KINDERGARDEN_HOME=/home/robin_wang/kindergarden
export MPLCONFIGDIR=/tmp/matplotlib
export PYTHONDONTWRITEBYTECODE=1
```

## Environment Usage

Direct KinDER usage:

```python
import kinder

kinder.register_all_environments()
env = kinder.make(
    "kinder/Motion2D-p2-v0",
    render_mode="rgb_array",
    allow_state_access=True,
)

obs, info = env.reset(seed=0)
frame = env.render()
full_state = env.unwrapped.get_state()
robot_state = full_state[:9]
action = env.action_space.sample()
next_obs, reward, terminated, truncated, info = env.step(action)
env.close()
```

Use the demo's own `env_id` when replaying, so p0/p1/p2 episodes are converted
with the matching environment:

```python
env = kinder.make(demo["env_id"], render_mode="rgb_array", allow_state_access=True)
```

## Motion2D Action Space

Action is the 5D continuous CRV robot action:

```text
[dx, dy, dtheta, darm, vac]
```

Bounds:

```text
dx      [-0.05, 0.05]
dy      [-0.05, 0.05]
dtheta  [-0.19634955, 0.19634955]  # +/- pi/16
darm    [-0.1, 0.1]
vac     [0.0, 1.0]
```

Semantics:

- `dx`, `dy`, `dtheta`, and `darm` are relative increments.
- `vac` is absolute, not a delta.
- Encode all five dimensions from the demonstration actions. Do not drop,
  overwrite, or hard-code `darm`/`vac`, because demonstrations may contain
  meaningful values in every dimension.
- In DreamZero, the real action dim is 5 and `action_mask` should mark all 5
  dims as valid.

## Robot State

The full Motion2D state starts with a 9D robot slice:

```text
full_state[0:9] = [
    x,
    y,
    theta,
    base_radius,
    arm_joint,
    arm_length,
    vacuum,
    gripper_height,
    gripper_width,
]
```

The object portion starts at index 9 and includes target/obstacle/object
features. DreamZero's state encoder should not consume that object portion for
the first Motion2D implementation.

Recommended conversion behavior:

```text
state = full_state[:9].astype(float32)
```

If preserving the full state is useful for debugging, store it under a separate
non-model key and keep it out of the DreamZero modality config.

## Demo Format And Alignment

Load raw KinDER demos with:

```python
from pathlib import Path
from kinder.utils import load_demo

demo = load_demo(Path(".../Motion2D-p2/38/1763423944.p"))
```

Required fields:

```text
env_id
timestamp
seed
observations
actions
rewards
terminated
truncated
```

Alignment:

```text
observations length = actions length + 1
actions[i] maps frame/state[i] -> frame/state[i + 1]
```

For DreamZero preprocessing, replay each demo instead of trusting any stored
frames:

```python
demo = load_demo(path)
env = kinder.make(demo["env_id"], render_mode="rgb_array", allow_state_access=True)
obs, _ = env.reset(seed=demo["seed"])

frames = []
robot_states = []
actions = []

for action in demo["actions"]:
    frames.append(env.render())
    robot_states.append(env.unwrapped.get_state()[:9])
    actions.append(action)
    obs, reward, terminated, truncated, info = env.step(action)
```

This writes one training row per action, with `frame[i]` and `robot_state[i]`
aligned to `action[i]`.

## Available Raw Data

Raw KinDER demos currently found locally:

```text
Motion2D-p0: 111 demos
Motion2D-p1: 64 demos
Motion2D-p2: 113 demos
```

Use p0/p1/p2 together for the first Motion2D SFT dataset. Other Motion2D
variants can be revisited later.

## DreamZero/RLinf Integration Plan

Preferred first path:

1. Add a Kinder Motion2D-to-LeRobot conversion script.
2. Replay raw `Motion2D-p0`, `Motion2D-p1`, and `Motion2D-p2` demos.
3. Render frames, extract `robot_state = full_state[:9]`, and keep every 5D
   action exactly as provided by the demo.
4. Write one local LeRobot dataset containing p0/p1/p2 episodes.
5. Add a `kinder_motion2d` DreamZero embodiment transform.
6. Add a `kinder_motion2d` metadata preset.
7. Add an SFT config and one 20-step smoke job.

Suggested LeRobot feature schema:

```text
image    uint8 image, shape [H, W, 3]
state    float32, shape [9]
actions  float32, shape [5]
task     string
env_id   string, optional but useful for p0/p1/p2 inspection
```

Suggested task text:

```text
A top-down 2D navigation scene. The round purple robot moves through the maze, avoids all black wall obstacles, and reaches the blue square goal on the right. Keep the same simple white background, black walls, purple circular robot, and blue square target. The robot should move smoothly and must not pass through obstacles.
```

For DreamZero transform keys, use the same simple state/action convention as
LIBERO:

```text
video.image
state.state
action.actions
annotation.task
```

Since Motion2D has one rendered view, `concat_multiview_video` can return the
single view unchanged.

## Motion2D 10-Episode Conversion Smoke

Converter script:

```bash
MPLCONFIGDIR=/tmp/matplotlib \
/home/robin_wang/miniforge3/envs/swm-kinder/bin/python \
  toolkits/lerobot/convert_kinder_motion2d_to_lerobot.py \
  --kinder-root /home/robin_wang/kindergarden \
  --demo-root /home/robin_wang/kindergarden/demos \
  --output-root /home/robin_wang/dream-zero/data/kinder_motion2d_10eps \
  --passages 0 1 2 \
  --max-episodes 10 \
  --image-height 160 \
  --image-width 320 \
  --fps 20 \
  --overwrite
```

Output dataset:

```text
/home/robin_wang/dream-zero/data/kinder_motion2d_10eps
```

The conversion is intentionally local first. After validation, sync the dataset
to the cluster NAS:

```bash
scp -P 32032 -r \
  /home/robin_wang/dream-zero/data/kinder_motion2d_10eps \
  root@172.20.0.26:/data/nas_ray/home/robin_wang/dream-zero/data/
```

Local smoke result:

```text
episodes: 10
frames: 670
state shape: [670, 9]
action shape: [670, 5]
image shape: [160, 320, 3]
```

The converter writes LeRobot v2 image-in-parquet data, so the first loading
test does not depend on mp4 decoding. Important files:

```text
meta/info.json
meta/modality.json
meta/stats.json
meta/episodes.jsonl
meta/tasks.jsonl
meta/conversion.jsonl
metadata.json
data/chunk-000/episode_000000.parquet
```

`metadata.json` contains the DreamZero embodiment entry `kinder_motion2d`.
Its video modality resolution is written as `[320, 160]` because Groot
`VideoToTensor` checks THWC input as `(width, height)`. This does not change the
actual image feature shape in `meta/info.json`, which remains `[160, 320, 3]`.
`meta/modality.json` maps:

```text
image -> video.image
state -> state.state
actions -> action.actions
task -> annotation.task
```

## DreamZero Config Notes

For the 10-episode smoke, use SFT with full-parameter DreamZero training:

```text
actor.model.is_lora=false
actor.model.action_head_cfg.config.train_architecture=full
```

The 10-episode dataset is too small for meaningful generalization. The first
goal is an overfit smoke test: batch construction works, video/state action
masks are correct, `train/loss` and `train/action_loss` log, and the checkpoint
path is writable. After that, convert more p0/p1/p2 episodes before raising
steps.

For the 10-episode smoke, use `max_chunk_size=1`, which gives one 9-frame video
chunk, one robot-state token, and one 16-step action chunk per sample. This
keeps even the shortest 39-frame Motion2D demonstrations sampleable. Larger
datasets can move back to `max_chunk_size=2` or `4`.

Set these explicitly for Kinder Motion2D:

```yaml
actor:
  model:
    embodiment_tag: kinder_motion2d
    action_dim: 32
    max_action_dim: 32
    max_state_dim: 64
    action_horizon: 16
    num_action_per_block: 16
    target_video_height: 160
    target_video_width: 320
```

`action_dim=32` is DreamZero padded action width. The real Kinder action dim is
5, and `action_mask` should mark all 5 dims as valid.

`max_state_dim=64` can stay as the padded DreamZero width, but the real
model-facing Kinder state dim is 9. The `state_mask` should mark only the 9
robot dims as valid.

Keep `target_video_height` and `target_video_width` explicit. The model config
default still contains `176x320`; do not rely on defaults.

## Motion2D Full SFT Smoke

After the 10-episode dataset is copied to NAS, submit:

```bash
md_ai_kit submit scripts/jobs/cluster_train_dreamzero_kinder_motion2d_full_sft_20.yaml --schedule
```

The job expects:

```text
KINDER_MOTION2D_DATA_ROOT=/data/nas_ray/home/robin_wang/dream-zero/data/kinder_motion2d_10eps
DREAMZERO_METADATA_JSON=/data/nas_ray/home/robin_wang/dream-zero/data/kinder_motion2d_10eps/metadata.json
RLINF_CONFIG_NAME=kinder_motion2d_sft_dreamzero_5b_full_10eps
PER_DEVICE_BS=1
GLOBAL_BATCH_SIZE=8
MAX_STEPS=20
max_chunk_size=1
num_frames=9
```

Success criteria:

```text
RLinf DreamZero KinDER Motion2D runtime imports OK
DreamZero KinDER Motion2D metadata OK
Trainable parameters in diffusion model is 5.6B full parameters
logs include train/loss, train/dynamics_loss, and train/action_loss
target_video_height=160 and target_video_width=320 in the resolved config
```

## Base Wan2.2 Motion2D Video Smoke

Before converting Motion2D data for SFT, run a single-episode video prediction
smoke test with the original Wan2.2-TI2V-5B weights only:

```bash
md_ai_kit submit scripts/jobs/cluster_predict_wan22_5b_kinder_motion2d_episode.yaml --schedule
```

This job is intentionally not a training job. It does not load RLinf actor
weights, DreamZero SFT weights, or any converted checkpoint. It only loads the
raw Wan2.2 component files:

```text
Wan2.2-TI2V-5B diffusion shards
Wan2.2 T5 text encoder
Wan2.2 VAE
Wan2.1 CLIP image encoder
umt5-xxl tokenizer
```

The smoke script replays one `Motion2D-p2` demonstration, renders the single
KinDER camera with `env.render()`, resizes frames to `160x320`, samples a few
context frames, and runs a text/image-conditioned Wan video prediction. Default
text prompt:

```text
A top-down 2D navigation scene. The round purple robot moves through the maze, avoids all black wall obstacles, and reaches the blue square goal on the right. Keep the same simple white background, black walls, purple circular robot, and blue square target. The robot should move smoothly and must not pass through obstacles.
```

Current smoke defaults:

```text
NUM_INFERENCE_STEPS=20
CFG_SCALE=3.0
```

DreamZero initializes a 16-entry `dit_step_mask` for its native 16-step schedule.
The Motion2D base-video smoke script adjusts this mask to an all-run mask when
`NUM_INFERENCE_STEPS` is not 16, so a 20-step smoke does not hit
`IndexError: list index out of range` in `should_run_model`.

Outputs are written under:

```text
/data/nas_ray/home/robin_wang/dream-zero/eval_outputs/kinder_motion2d_wan22_base_smoke
```

Expected files:

```text
*_context_160x320.mp4
*_context_vae_recon_160x320.mp4
*_wan22_base_pred_160x320.mp4
*_wan22_base_manifest.json
```

Use `*_context_vae_recon_160x320.mp4` as the first diagnostic. If this file is
clean but `*_wan22_base_pred_160x320.mp4` is noisy, the issue is in diffusion
sampling or the DreamZero Wan wrapper path. If the VAE reconstruction is also
corrupted, check frame normalization, temporal length, VAE weights, and
`160x320` latent layout first.

## Open Implementation Checks

- `kinder_motion2d` uses embodiment projector id `22`.
- Ensure the id stays consistent in:
  - `EmbodimentTag`
  - `_EMBODIMENT_REGISTRY`
  - `DEFAULT_TAG_MAPPING`
  - config overrides
- Put converted LeRobot data on a NAS path visible from cluster before running
  cluster jobs.
- Add a smoke test that loads one batch through `build_dreamzero_sft_dataloader`
  and checks:
  - video shape after transform
  - state mask has 9 true dims
  - action mask has 5 true dims
  - all 5 action dimensions are preserved and normalized into `[-1, 1]`
  - target video size is `160x320`
