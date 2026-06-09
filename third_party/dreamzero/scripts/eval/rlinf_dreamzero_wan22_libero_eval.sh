#!/bin/bash
# Evaluate a vendored RLinf DreamZero Wan2.2 5B checkpoint in LIBERO.

set -euo pipefail

export HYDRA_FULL_ERROR=1
export MUJOCO_GL=${MUJOCO_GL:-osmesa}
export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}
export ROBOT_PLATFORM=${ROBOT_PLATFORM:-LIBERO}
export LIBERO_TYPE=${LIBERO_TYPE:-standard}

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
    echo "ERROR: No groot/ under $DREAMZERO_ROOT. Set DREAMZERO_ROOT to md_dream/dreamzero."
    exit 1
fi

RLINF_ROOT=${RLINF_ROOT:-"$DREAMZERO_ROOT/third_party/RLinf"}
if [ ! -d "$RLINF_ROOT/rlinf" ]; then
    echo "ERROR: No rlinf/ under $RLINF_ROOT. Vendored RLinf is missing."
    exit 1
fi

WAN22_CKPT_DIR=${WAN22_CKPT_DIR:-"$DREAMZERO_ROOT/checkpoints/Wan2.2-TI2V-5B"}
IMAGE_ENCODER_DIR=${IMAGE_ENCODER_DIR:-"$DREAMZERO_ROOT/checkpoints/Wan2.1-I2V-14B-480P"}
TOKENIZER_DIR=${TOKENIZER_DIR:-"$DREAMZERO_ROOT/checkpoints/umt5-xxl"}

export WAN22_TEXT_ENCODER_PATH=${WAN22_TEXT_ENCODER_PATH:-"$WAN22_CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth"}
export WAN22_VAE_PATH=${WAN22_VAE_PATH:-"$WAN22_CKPT_DIR/Wan2.2_VAE.pth"}
export IMAGE_ENCODER_PATH=${IMAGE_ENCODER_PATH:-"$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"}

RLINF_OUTPUT_ROOT=${RLINF_OUTPUT_ROOT:-"$DREAMZERO_ROOT/checkpoints/rlinf_dreamzero_wan22_5b_libero_original_50k"}
RLINF_EXPERIMENT_NAME=${RLINF_EXPERIMENT_NAME:-rlinf_dreamzero_wan22_5b_libero_original_50k}
RLINF_STEP=${RLINF_STEP:-9000}
RLINF_RUN_DIR=${RLINF_RUN_DIR:-"$RLINF_OUTPUT_ROOT/$RLINF_EXPERIMENT_NAME"}
RLINF_ACTOR_CKPT_DIR=${RLINF_ACTOR_CKPT_DIR:-"$RLINF_RUN_DIR/checkpoints/global_step_${RLINF_STEP}/actor"}
RLINF_DCP_PATH=${RLINF_DCP_PATH:-"$RLINF_ACTOR_CKPT_DIR/dcp_checkpoint"}
RLINF_MODEL_PT=${RLINF_MODEL_PT:-"$RLINF_ACTOR_CKPT_DIR/model_state_dict/model.pt"}

EVAL_EXPERIMENT_NAME=${EVAL_EXPERIMENT_NAME:-"rlinf_wan22_5b_libero_step${RLINF_STEP}_one_episode"}
EVAL_OUTPUT_ROOT=${EVAL_OUTPUT_ROOT:-"$DREAMZERO_ROOT/eval_outputs/$EVAL_EXPERIMENT_NAME"}
EVAL_NUM_ENVS=${EVAL_NUM_ENVS:-1}
EVAL_ROLLOUT_EPOCH=${EVAL_ROLLOUT_EPOCH:-1}
EVAL_SPECIFIC_RESET_ID=${EVAL_SPECIFIC_RESET_ID:-0}
EVAL_MAX_EPISODE_STEPS=${EVAL_MAX_EPISODE_STEPS:-240}
EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH=${EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH:-240}
LIBERO_CAMERA_SIZE=${LIBERO_CAMERA_SIZE:-256}

DREAMZERO_METADATA_JSON=${DREAMZERO_METADATA_JSON:-"$DREAMZERO_ROOT/metadata/libero_sim_metadata.json"}
RLINF_LOGGER_BACKENDS=${RLINF_LOGGER_BACKENDS:-"[tensorboard]"}
RLINF_WANDB_PROJECT=${RLINF_WANDB_PROJECT:-dreamzero}
WANDB_MODE=${WANDB_MODE:-offline}
RLINF_TARGET_VIDEO_HEIGHT=${RLINF_TARGET_VIDEO_HEIGHT:-160}
RLINF_TARGET_VIDEO_WIDTH=${RLINF_TARGET_VIDEO_WIDTH:-320}
RLINF_TARGET_VIEW_HEIGHT=${RLINF_TARGET_VIEW_HEIGHT:-160}
RLINF_TARGET_VIEW_WIDTH=${RLINF_TARGET_VIEW_WIDTH:-160}
LIBERO_SOURCE_ROOT=${LIBERO_SOURCE_ROOT:-}
LIBERO_GIT_URL=${LIBERO_GIT_URL:-https://github.com/RLinf/LIBERO.git}
LIBERO_CLONE_IF_MISSING=${LIBERO_CLONE_IF_MISSING:-true}
LIBERO_CLONE_RETRIES=${LIBERO_CLONE_RETRIES:-3}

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

clone_libero_with_retry() {
    local attempt
    mkdir -p "$(dirname "$LIBERO_SOURCE_ROOT")"
    for attempt in $(seq 1 "$LIBERO_CLONE_RETRIES"); do
        echo "Cloning LIBERO attempt ${attempt}/${LIBERO_CLONE_RETRIES}: $LIBERO_GIT_URL"
        rm -rf "$LIBERO_SOURCE_ROOT"
        if git -c http.version=HTTP/1.1 clone --depth 1 --filter=blob:none \
            "$LIBERO_GIT_URL" "$LIBERO_SOURCE_ROOT"; then
            return 0
        fi
        sleep $((attempt * 5))
    done
    echo "ERROR: failed to clone LIBERO after $LIBERO_CLONE_RETRIES attempts" >&2
    return 1
}

export DREAMZERO_ROOT
export RLINF_ROOT
export EMBODIED_PATH="$RLINF_ROOT/examples/embodiment"
export REPO_PATH="$RLINF_ROOT"
export DREAMZERO_PATH="$DREAMZERO_ROOT"
export WAN22_CKPT_DIR
export IMAGE_ENCODER_DIR
export TOKENIZER_DIR
export WANDB_MODE
export PYTHONPATH="$RLINF_ROOT:$DREAMZERO_ROOT:${PYTHONPATH:-}"

echo "RLinf DreamZero Wan2.2 5B LIBERO eval"
echo "DREAMZERO_ROOT=$DREAMZERO_ROOT"
echo "RLINF_ROOT=$RLINF_ROOT"
echo "RLINF_OUTPUT_ROOT=$RLINF_OUTPUT_ROOT"
echo "RLINF_EXPERIMENT_NAME=$RLINF_EXPERIMENT_NAME"
echo "RLINF_STEP=$RLINF_STEP"
echo "RLINF_RUN_DIR=$RLINF_RUN_DIR"
echo "RLINF_DCP_PATH=$RLINF_DCP_PATH"
echo "RLINF_MODEL_PT=$RLINF_MODEL_PT"
echo "EVAL_OUTPUT_ROOT=$EVAL_OUTPUT_ROOT"
echo "EVAL_NUM_ENVS=$EVAL_NUM_ENVS"
echo "EVAL_SPECIFIC_RESET_ID=$EVAL_SPECIFIC_RESET_ID"
echo "EVAL_MAX_EPISODE_STEPS=$EVAL_MAX_EPISODE_STEPS"
echo "EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH=$EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH"
echo "DREAMZERO_METADATA_JSON=$DREAMZERO_METADATA_JSON"
echo "RLINF_LOGGER_BACKENDS=$RLINF_LOGGER_BACKENDS"
echo "RLINF_WANDB_PROJECT=$RLINF_WANDB_PROJECT"
echo "WANDB_MODE=$WANDB_MODE"
echo "RLINF_TARGET_VIDEO_HEIGHT=$RLINF_TARGET_VIDEO_HEIGHT"
echo "RLINF_TARGET_VIDEO_WIDTH=$RLINF_TARGET_VIDEO_WIDTH"
echo "RLINF_TARGET_VIEW_HEIGHT=$RLINF_TARGET_VIEW_HEIGHT"
echo "RLINF_TARGET_VIEW_WIDTH=$RLINF_TARGET_VIEW_WIDTH"
echo "LIBERO_SOURCE_ROOT=${LIBERO_SOURCE_ROOT:-<unset>}"
echo "LIBERO_GIT_URL=$LIBERO_GIT_URL"
echo "LIBERO_CLONE_IF_MISSING=$LIBERO_CLONE_IF_MISSING"
echo "LIBERO_CLONE_RETRIES=$LIBERO_CLONE_RETRIES"

require_nonempty_dir "$RLINF_ROOT" RLINF_ROOT
require_file "$RLINF_ROOT/LICENSE" "RLinf LICENSE"
require_file "$RLINF_ROOT/examples/embodiment/eval_embodied_agent.py" "RLinf embodied eval entry"
require_file "$RLINF_ROOT/examples/embodiment/config/libero_spatial_eval_dreamzero.yaml" "RLinf DreamZero Libero eval config"
require_file "$RLINF_ROOT/rlinf/utils/ckpt_convertor/fsdp_convertor/convert_dcp_to_pt.py" "RLinf DCP convertor"
require_file "$RLINF_ROOT/rlinf/models/embodiment/dreamzero/dreamzero_policy.py" "RLinf DreamZero policy"
require_dir "$WAN22_CKPT_DIR" WAN22_CKPT_DIR
require_file "$WAN22_TEXT_ENCODER_PATH" "Wan2.2 text encoder"
require_file "$WAN22_VAE_PATH" "Wan2.2 VAE"
require_file "$WAN22_CKPT_DIR/diffusion_pytorch_model.safetensors.index.json" "Wan2.2 DiT index"
require_file "$IMAGE_ENCODER_PATH" "Wan2.1 CLIP image encoder"
require_nonempty_dir "$TOKENIZER_DIR" TOKENIZER_DIR
require_file "$DREAMZERO_METADATA_JSON" "DreamZero Libero metadata"
require_nonempty_dir "$RLINF_DCP_PATH" "RLinf global_step_${RLINF_STEP} actor DCP checkpoint"
require_file "$RLINF_DCP_PATH/.metadata" "RLinf DCP metadata"

if ! python - <<'PY'
import importlib
import importlib.util

missing = []
for module in ("robosuite", "bddl", "libero"):
    if importlib.util.find_spec(module) is None:
        missing.append(f"{module}: package not found")
for module in ("bddl", "libero.libero.benchmark"):
    importlib.import_module(module)
if missing:
    raise SystemExit(
        "LIBERO eval runtime packages missing:\n  - " + "\n  - ".join(missing)
    )
print("LIBERO environment package/import checks OK")
PY
then
    if [ -n "$LIBERO_SOURCE_ROOT" ] && [ -d "$LIBERO_SOURCE_ROOT" ]; then
        echo "Installing LIBERO from LIBERO_SOURCE_ROOT=$LIBERO_SOURCE_ROOT"
        python -m pip install -e "$LIBERO_SOURCE_ROOT"
    elif [ -n "$LIBERO_SOURCE_ROOT" ] && [ "$LIBERO_CLONE_IF_MISSING" = "true" ]; then
        echo "Cloning LIBERO to LIBERO_SOURCE_ROOT=$LIBERO_SOURCE_ROOT"
        clone_libero_with_retry
        python -m pip install -e "$LIBERO_SOURCE_ROOT"
    elif [ -n "$LIBERO_SOURCE_ROOT" ]; then
        echo "ERROR: LIBERO_SOURCE_ROOT does not exist and LIBERO_CLONE_IF_MISSING=false: $LIBERO_SOURCE_ROOT" >&2
        exit 1
    fi
    python - <<'PY'
import importlib
import importlib.util

missing = []
for module in ("robosuite", "bddl", "libero"):
    if importlib.util.find_spec(module) is None:
        missing.append(f"{module}: package not found")
for module in ("bddl", "libero.libero.benchmark"):
    try:
        importlib.import_module(module)
    except Exception as exc:
        missing.append(f"{module}: {exc}")
if missing:
    raise SystemExit(
        "ERROR: LIBERO eval runtime is incomplete:\n  - " + "\n  - ".join(missing)
    )
print("LIBERO environment package/import checks OK")
PY
fi

mkdir -p "$(dirname "$RLINF_MODEL_PT")" "$EVAL_OUTPUT_ROOT/video/eval_env" "$EVAL_OUTPUT_ROOT/video/model_pred"
if [ ! -f "$RLINF_MODEL_PT" ]; then
    echo "Converting RLinf DCP checkpoint to state_dict: $RLINF_MODEL_PT"
    python "$RLINF_ROOT/rlinf/utils/ckpt_convertor/fsdp_convertor/convert_dcp_to_pt.py" \
        --dcp_path "$RLINF_DCP_PATH" \
        --output_path "$RLINF_MODEL_PT"
else
    echo "Using existing converted state_dict: $RLINF_MODEL_PT"
fi
require_file "$RLINF_MODEL_PT" "converted RLinf model state_dict"

export RLINF_DREAMZERO_SAVE_PRED_VIDEO_DIR="$EVAL_OUTPUT_ROOT/video/model_pred"
export RLINF_DREAMZERO_PRED_VIDEO_FPS=${RLINF_DREAMZERO_PRED_VIDEO_FPS:-5}
export RLINF_DREAMZERO_PRED_VIDEO_MAX_BATCH=${RLINF_DREAMZERO_PRED_VIDEO_MAX_BATCH:-1}

cmd=(
    python "$RLINF_ROOT/examples/embodiment/eval_embodied_agent.py"
    --config-path "$RLINF_ROOT/examples/embodiment/config"
    --config-name libero_spatial_eval_dreamzero
    runner.logger.log_path="$EVAL_OUTPUT_ROOT"
    runner.logger.project_name="$RLINF_WANDB_PROJECT"
    runner.logger.experiment_name="$EVAL_EXPERIMENT_NAME"
    runner.logger.logger_backends="$RLINF_LOGGER_BACKENDS"
    runner.ckpt_path="$RLINF_MODEL_PT"
    algorithm.eval_rollout_epoch="$EVAL_ROLLOUT_EPOCH"
    env.train.total_num_envs=1
    env.train.max_episode_steps="$EVAL_MAX_EPISODE_STEPS"
    env.train.max_steps_per_rollout_epoch="$EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH"
    env.eval.total_num_envs="$EVAL_NUM_ENVS"
    env.eval.auto_reset=false
    env.eval.ignore_terminations=true
    env.eval.max_episode_steps="$EVAL_MAX_EPISODE_STEPS"
    env.eval.max_steps_per_rollout_epoch="$EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH"
    env.eval.group_size=1
    env.eval.use_fixed_reset_state_ids=true
    env.eval.use_ordered_reset_state_ids=true
    env.eval.specific_reset_id="$EVAL_SPECIFIC_RESET_ID"
    env.eval.video_cfg.save_video=true
    env.eval.video_cfg.info_on_video=true
    env.eval.video_cfg.video_base_dir="$EVAL_OUTPUT_ROOT/video/eval_env"
    env.eval.init_params.camera_heights="$LIBERO_CAMERA_SIZE"
    env.eval.init_params.camera_widths="$LIBERO_CAMERA_SIZE"
    rollout.pipeline_stage_num=1
    actor.model.tokenizer_path="$TOKENIZER_DIR"
    actor.model.diffusion_model_pretrained_path="$WAN22_CKPT_DIR"
    actor.model.text_encoder_pretrained_path="$WAN22_TEXT_ENCODER_PATH"
    actor.model.image_encoder_pretrained_path="$IMAGE_ENCODER_PATH"
    actor.model.vae_pretrained_path="$WAN22_VAE_PATH"
    actor.model.metadata_json_path="$DREAMZERO_METADATA_JSON"
    actor.model.target_video_height="$RLINF_TARGET_VIDEO_HEIGHT"
    actor.model.target_video_width="$RLINF_TARGET_VIDEO_WIDTH"
    +actor.model.target_view_height="$RLINF_TARGET_VIEW_HEIGHT"
    +actor.model.target_view_width="$RLINF_TARGET_VIEW_WIDTH"
    actor.model.action_horizon=16
    actor.model.num_action_chunks=16
    actor.model.num_action_per_block=16
    actor.model.embodiment_tag=libero_sim
)

printf "Running command:"
printf " %q" "${cmd[@]}"
printf "\n"
"${cmd[@]}" 2>&1 | tee "$EVAL_OUTPUT_ROOT/eval_embodiment.log"

echo "LIBERO eval outputs:"
echo "  env video:   $EVAL_OUTPUT_ROOT/video/eval_env"
echo "  model video: $EVAL_OUTPUT_ROOT/video/model_pred"
echo "  log:         $EVAL_OUTPUT_ROOT/eval_embodiment.log"
