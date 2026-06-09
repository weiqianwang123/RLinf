#!/bin/bash
# Run vendored RLinf DreamZero SFT against the local md_dream DreamZero package.

set -euo pipefail

export HYDRA_FULL_ERROR=1
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-egl}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
if [ -n "${DREAMZERO_ROOT:-}" ] && [ -d "$DREAMZERO_ROOT/groot" ]; then
    :
elif [ -d "$SCRIPT_REPO_ROOT/groot" ]; then
    DREAMZERO_ROOT="$SCRIPT_REPO_ROOT"
else
    DREAMZERO_ROOT="${DREAMZERO_ROOT:-/root/dreamzero}"
fi

if [ ! -d "$DREAMZERO_ROOT/groot" ]; then
    echo "ERROR: No groot/ under $DREAMZERO_ROOT. Set DREAMZERO_ROOT to the md_dream/dreamzero root."
    exit 1
fi

RLINF_ROOT=${RLINF_ROOT:-"$DREAMZERO_ROOT/third_party/RLinf"}
if [ ! -d "$RLINF_ROOT/rlinf" ]; then
    echo "ERROR: No rlinf/ under $RLINF_ROOT. Vendored RLinf is missing."
    exit 1
fi

DROID_DATA_ROOT=${DROID_DATA_ROOT:-"$DREAMZERO_ROOT/data/droid_lerobot"}
WAN22_CKPT_DIR=${WAN22_CKPT_DIR:-"$DREAMZERO_ROOT/checkpoints/Wan2.2-TI2V-5B"}
IMAGE_ENCODER_DIR=${IMAGE_ENCODER_DIR:-"$DREAMZERO_ROOT/checkpoints/Wan2.1-I2V-14B-480P"}
TOKENIZER_DIR=${TOKENIZER_DIR:-"$DREAMZERO_ROOT/checkpoints/umt5-xxl"}

export WAN22_TEXT_ENCODER_PATH=${WAN22_TEXT_ENCODER_PATH:-"$WAN22_CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth"}
export WAN22_VAE_PATH=${WAN22_VAE_PATH:-"$WAN22_CKPT_DIR/Wan2.2_VAE.pth"}
export IMAGE_ENCODER_PATH=${IMAGE_ENCODER_PATH:-"$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"}

OUTPUT_DIR=${OUTPUT_DIR:-"$DREAMZERO_ROOT/checkpoints/rlinf_dreamzero_wan22_5b_droid_gb16_5k"}
export RLINF_OUTPUT_ROOT=${RLINF_OUTPUT_ROOT:-"$OUTPUT_DIR"}
export RLINF_EXPERIMENT_NAME=${RLINF_EXPERIMENT_NAME:-"rlinf_dreamzero_wan22_5b_droid_gb16_5k"}
export DREAMZERO_METADATA_JSON=${DREAMZERO_METADATA_JSON:-"$OUTPUT_DIR/metadata/droid_oxe_metadata.json"}
export RLINF_LOGGER_BACKENDS=${RLINF_LOGGER_BACKENDS:-"[tensorboard]"}
export RLINF_WANDB_PROJECT=${RLINF_WANDB_PROJECT:-dreamzero}
export WANDB_MODE=${WANDB_MODE:-offline}

RLINF_CONFIG_NAME=${RLINF_CONFIG_NAME:-droid_sft_dreamzero_5b_gb16_5k}
NUM_GPUS=${NUM_GPUS:-8}
PER_DEVICE_BS=${PER_DEVICE_BS:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-16}
MAX_STEPS=${MAX_STEPS:-5000}
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
RLINF_DATALOADER_NUM_WORKERS=${RLINF_DATALOADER_NUM_WORKERS:-4}
RLINF_PREFETCH_FACTOR=${RLINF_PREFETCH_FACTOR:-8}
RLINF_SAVE_FULL_MODEL_WEIGHTS=${RLINF_SAVE_FULL_MODEL_WEIGHTS:-true}
RLINF_VIDEO_BACKEND=${RLINF_VIDEO_BACKEND:-pyav}
RLINF_TARGET_VIDEO_HEIGHT=${RLINF_TARGET_VIDEO_HEIGHT:-}
RLINF_TARGET_VIDEO_WIDTH=${RLINF_TARGET_VIDEO_WIDTH:-}

require_dir() {
    if [ ! -d "$1" ]; then
        echo "ERROR: missing directory for $2: $1" >&2
        exit 1
    fi
}

require_nonempty_dir() {
    require_dir "$1" "$2"
    if [ -z "$(ls -A "$1" 2>/dev/null)" ]; then
        echo "ERROR: empty directory for $2: $1" >&2
        exit 1
    fi
}

require_file() {
    if [ ! -f "$1" ]; then
        echo "ERROR: missing file for $2: $1" >&2
        exit 1
    fi
}

repair_dreamzero_metadata_video_resolutions() {
    python - "$DREAMZERO_METADATA_JSON" "$DROID_DATA_ROOT" <<'PY'
import json
import sys
from pathlib import Path

metadata_path = Path(sys.argv[1])
dataset_root = Path(sys.argv[2])
info_path = dataset_root / "meta" / "info.json"
modality_path = dataset_root / "meta" / "modality.json"

if not metadata_path.exists() or not info_path.exists():
    raise SystemExit(0)

metadata = json.loads(metadata_path.read_text())
info = json.loads(info_path.read_text())
modality = json.loads(modality_path.read_text()) if modality_path.exists() else {}
features = info.get("features") or {}
video_cfg = modality.get("video") or {}
video_meta = (
    metadata.get("oxe_droid", {})
    .get("modalities", {})
    .get("video", {})
)

changed = []
for short_name, spec in video_meta.items():
    original_key = (video_cfg.get(short_name) or {}).get("original_key", short_name)
    feature = features.get(original_key) or features.get(short_name)
    if not feature:
        continue
    shape = feature.get("shape") or []
    names = feature.get("names") or []
    if "height" in names and "width" in names:
        height = int(shape[names.index("height")])
        width = int(shape[names.index("width")])
    elif len(shape) >= 2:
        height = int(shape[0])
        width = int(shape[1])
    else:
        continue
    expected = [width, height]
    current = list(spec.get("resolution") or [])
    if current != expected:
        spec["resolution"] = expected
        changed.append(f"{short_name}:{current}->{expected}")

if changed:
    metadata_path.write_text(json.dumps(metadata, indent=4) + "\n")
    print("Repaired DreamZero metadata video resolutions: " + ", ".join(changed))
else:
    print("DreamZero metadata video resolutions OK")
PY
}

case "$RLINF_SAVE_FULL_MODEL_WEIGHTS" in
    true|false) ;;
    *)
        echo "ERROR: RLINF_SAVE_FULL_MODEL_WEIGHTS must be true or false, got $RLINF_SAVE_FULL_MODEL_WEIGHTS"
        exit 1
        ;;
esac

require_nonempty_dir "$DROID_DATA_ROOT" DROID_DATA_ROOT
require_dir "$WAN22_CKPT_DIR" WAN22_CKPT_DIR
require_file "$WAN22_TEXT_ENCODER_PATH" "Wan2.2 text encoder"
require_file "$WAN22_VAE_PATH" "Wan2.2 VAE"
require_file "$WAN22_CKPT_DIR/diffusion_pytorch_model.safetensors.index.json" "Wan2.2 DiT index"
require_file "$WAN22_CKPT_DIR/diffusion_pytorch_model-00001-of-00003.safetensors" "Wan2.2 DiT shard 1"
require_file "$WAN22_CKPT_DIR/diffusion_pytorch_model-00002-of-00003.safetensors" "Wan2.2 DiT shard 2"
require_file "$WAN22_CKPT_DIR/diffusion_pytorch_model-00003-of-00003.safetensors" "Wan2.2 DiT shard 3"
require_file "$IMAGE_ENCODER_PATH" "Wan2.1 CLIP image encoder"
require_nonempty_dir "$TOKENIZER_DIR" TOKENIZER_DIR

mkdir -p "$RLINF_OUTPUT_ROOT" "$(dirname "$DREAMZERO_METADATA_JSON")"

export DREAMZERO_ROOT
export RLINF_ROOT
export EMBODIED_PATH="$RLINF_ROOT/examples/sft"
export REPO_PATH="$RLINF_ROOT"
export DREAMZERO_PATH="$DREAMZERO_ROOT"
export DROID_DATA_ROOT
export WAN22_CKPT_DIR
export IMAGE_ENCODER_DIR
export TOKENIZER_DIR
export PYTHONPATH="$RLINF_ROOT:$DREAMZERO_ROOT:${PYTHONPATH:-}"

if [ ! -f "$DREAMZERO_METADATA_JSON" ]; then
    echo "Generating DreamZero DROID metadata: $DREAMZERO_METADATA_JSON"
    python "$RLINF_ROOT/toolkits/lerobot/generate_dreamzero_metadata.py" \
        --preset oxe_droid \
        --dataset-root "$DROID_DATA_ROOT" \
        --output-metadata "$DREAMZERO_METADATA_JSON" \
        --merge
else
    echo "Using existing DreamZero DROID metadata: $DREAMZERO_METADATA_JSON"
fi
repair_dreamzero_metadata_video_resolutions

echo "RLinf DreamZero SFT"
echo "DREAMZERO_ROOT=$DREAMZERO_ROOT"
echo "RLINF_ROOT=$RLINF_ROOT"
echo "DROID_DATA_ROOT=$DROID_DATA_ROOT"
echo "WAN22_CKPT_DIR=$WAN22_CKPT_DIR"
echo "IMAGE_ENCODER_PATH=$IMAGE_ENCODER_PATH"
echo "TOKENIZER_DIR=$TOKENIZER_DIR"
echo "DREAMZERO_METADATA_JSON=$DREAMZERO_METADATA_JSON"
echo "RLINF_OUTPUT_ROOT=$RLINF_OUTPUT_ROOT"
echo "RLINF_EXPERIMENT_NAME=$RLINF_EXPERIMENT_NAME"
echo "RLINF_CONFIG_NAME=$RLINF_CONFIG_NAME"
echo "RLINF_LOGGER_BACKENDS=$RLINF_LOGGER_BACKENDS"
echo "RLINF_WANDB_PROJECT=$RLINF_WANDB_PROJECT"
echo "WANDB_MODE=$WANDB_MODE"
echo "NUM_GPUS=$NUM_GPUS"
echo "PER_DEVICE_BS=$PER_DEVICE_BS"
echo "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE"
echo "MAX_STEPS=$MAX_STEPS"
echo "SAVE_INTERVAL=$SAVE_INTERVAL"
echo "RLINF_SAVE_FULL_MODEL_WEIGHTS=$RLINF_SAVE_FULL_MODEL_WEIGHTS"
echo "RLINF_VIDEO_BACKEND=$RLINF_VIDEO_BACKEND"
echo "RLINF_TARGET_VIDEO_HEIGHT=${RLINF_TARGET_VIDEO_HEIGHT:-<config-default>}"
echo "RLINF_TARGET_VIDEO_WIDTH=${RLINF_TARGET_VIDEO_WIDTH:-<config-default>}"

extra_args=()
if [ -n "$RLINF_TARGET_VIDEO_HEIGHT" ]; then
    extra_args+=(actor.model.target_video_height="$RLINF_TARGET_VIDEO_HEIGHT")
fi
if [ -n "$RLINF_TARGET_VIDEO_WIDTH" ]; then
    extra_args+=(actor.model.target_video_width="$RLINF_TARGET_VIDEO_WIDTH")
fi

python "$RLINF_ROOT/examples/sft/train_vla_sft.py" \
    --config-path "$DREAMZERO_ROOT/configs/rlinf" \
    --config-name "$RLINF_CONFIG_NAME" \
    runner.logger.log_path="$RLINF_OUTPUT_ROOT" \
    runner.logger.project_name="$RLINF_WANDB_PROJECT" \
    runner.logger.experiment_name="$RLINF_EXPERIMENT_NAME" \
    runner.logger.logger_backends="$RLINF_LOGGER_BACKENDS" \
    runner.max_steps="$MAX_STEPS" \
    runner.save_interval="$SAVE_INTERVAL" \
    runner.log_interval="$LOG_INTERVAL" \
    data.train_data_paths="$DROID_DATA_ROOT" \
    data.num_workers="$RLINF_DATALOADER_NUM_WORKERS" \
    data.prefetch_factor="$RLINF_PREFETCH_FACTOR" \
    data.video_backend="$RLINF_VIDEO_BACKEND" \
    actor.micro_batch_size="$PER_DEVICE_BS" \
    actor.global_batch_size="$GLOBAL_BATCH_SIZE" \
    actor.model.tokenizer_path="$TOKENIZER_DIR" \
    actor.model.diffusion_model_pretrained_path="$WAN22_CKPT_DIR" \
    actor.model.text_encoder_pretrained_path="$WAN22_TEXT_ENCODER_PATH" \
    actor.model.image_encoder_pretrained_path="$IMAGE_ENCODER_PATH" \
    actor.model.vae_pretrained_path="$WAN22_VAE_PATH" \
    actor.model.metadata_json_path="$DREAMZERO_METADATA_JSON" \
    actor.optim.total_training_steps="$MAX_STEPS" \
    actor.fsdp_config.save_full_model_weights="$RLINF_SAVE_FULL_MODEL_WEIGHTS" \
    "${extra_args[@]}"
