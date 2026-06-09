#!/bin/bash
# DreamZero DROID Full Fine-Tuning Script with Wan2.2-TI2V-5B backbone and FSDP
#
# Usage:
#   bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh
#
# Prerequisites:
#   - DROID dataset in LeRobot format at DROID_DATA_ROOT
#   - Wan2.2-TI2V-5B weights at WAN22_CKPT_DIR
#   - Wan2.1 CLIP image encoder at IMAGE_ENCODER_DIR
#   - umt5-xxl tokenizer at TOKENIZER_DIR

export HYDRA_FULL_ERROR=1

# Repo root (same logic as droid_training_wan22.sh)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
if [ -n "$DREAMZERO_ROOT" ] && [ -d "$DREAMZERO_ROOT/groot" ]; then
    :
elif [ -d "/root/yejink/dreamzero/groot" ]; then
    DREAMZERO_ROOT=/root/yejink/dreamzero
elif [ -d "/root/dreamzero/groot" ]; then
    DREAMZERO_ROOT=/root/dreamzero
elif [ -d "$SCRIPT_REPO_ROOT/groot" ]; then
    DREAMZERO_ROOT="$SCRIPT_REPO_ROOT"
else
    DREAMZERO_ROOT="${DREAMZERO_ROOT:-/root/yejink/dreamzero}"
fi
if [ ! -d "$DREAMZERO_ROOT/groot" ]; then
    echo "ERROR: No groot/ under $DREAMZERO_ROOT. Set DREAMZERO_ROOT to the dreamzero repo root that contains groot/."
    exit 1
fi

# ============ USER CONFIGURATION ============
DROID_DATA_ROOT=${DROID_DATA_ROOT:-"$DREAMZERO_ROOT/data/droid_lerobot"}
if [ "$DROID_DATA_ROOT" = "./data/droid_lerobot" ]; then
    DROID_DATA_ROOT="$DREAMZERO_ROOT/data/droid_lerobot"
fi
OUTPUT_DIR=${OUTPUT_DIR:-"$DREAMZERO_ROOT/checkpoints/dreamzero_droid_wan22_full_fsdp"}

NUM_GPUS=${NUM_GPUS:-4}
PER_DEVICE_BS=${PER_DEVICE_BS:-1}
# Global batch: default = NUM_GPUS * PER_DEVICE_BS. Override for larger effective batch.
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-$((NUM_GPUS * PER_DEVICE_BS))}
MAX_STEPS=${MAX_STEPS:-200000}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}
DATASET_SHARD_SAMPLING_RATE=${DATASET_SHARD_SAMPLING_RATE:-0.1}
SKIP_IF_MODEL_READY=${SKIP_IF_MODEL_READY:-false}
FSDP_VERSION=${FSDP_VERSION:-2}
FSDP_ACTIVATION_CHECKPOINTING=${FSDP_ACTIVATION_CHECKPOINTING:-true}
DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING=${DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING:-false}
DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING=${DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING:-false}
DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING=${DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING:-false}
DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL=${DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL:-REENTRANT}
FSDP_TRANSFORMER_LAYER_CLS=${FSDP_TRANSFORMER_LAYER_CLS:-CausalWanAttentionBlock}
FSDP_BACKWARD_PREFETCH=${FSDP_BACKWARD_PREFETCH:-NO_PREFETCH}
FSDP_USE_ORIG_PARAMS=${FSDP_USE_ORIG_PARAMS:-true}
FSDP_CPU_OFFLOAD=${FSDP_CPU_OFFLOAD:-false}

case "$FSDP_VERSION" in
    1|2) ;;
    *)
        echo "ERROR: FSDP_VERSION must be 1 or 2, got $FSDP_VERSION"
        exit 1
        ;;
esac

case "$FSDP_ACTIVATION_CHECKPOINTING" in
    true|false) ;;
    *)
        echo "ERROR: FSDP_ACTIVATION_CHECKPOINTING must be true or false, got $FSDP_ACTIVATION_CHECKPOINTING"
        exit 1
        ;;
esac

case "$DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING" in
    true|false) ;;
    *)
        echo "ERROR: DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING must be true or false, got $DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING"
        exit 1
        ;;
esac

case "$DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING" in
    true|false) ;;
    *)
        echo "ERROR: DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING must be true or false, got $DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"
        exit 1
        ;;
esac

case "$DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING" in
    true|false) ;;
    *)
        echo "ERROR: DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING must be true or false, got $DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"
        exit 1
        ;;
esac

case "$DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL" in
    REENTRANT|NO_REENTRANT|reentrant|no_reentrant) ;;
    *)
        echo "ERROR: DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL must be REENTRANT or NO_REENTRANT, got $DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL"
        exit 1
        ;;
esac

case "$FSDP_USE_ORIG_PARAMS" in
    true|false) ;;
    *)
        echo "ERROR: FSDP_USE_ORIG_PARAMS must be true or false, got $FSDP_USE_ORIG_PARAMS"
        exit 1
        ;;
esac

case "$FSDP_CPU_OFFLOAD" in
    true|false) ;;
    *)
        echo "ERROR: FSDP_CPU_OFFLOAD must be true or false, got $FSDP_CPU_OFFLOAD"
        exit 1
        ;;
esac

case "$SKIP_IF_MODEL_READY" in
    true|false) ;;
    *)
        echo "ERROR: SKIP_IF_MODEL_READY must be true or false, got $SKIP_IF_MODEL_READY"
        exit 1
        ;;
esac

# Wan2.2-TI2V-5B checkpoint
WAN22_CKPT_DIR=${WAN22_CKPT_DIR:-"$DREAMZERO_ROOT/checkpoints/Wan2.2-TI2V-5B"}
IMAGE_ENCODER_DIR=${IMAGE_ENCODER_DIR:-"$DREAMZERO_ROOT/checkpoints/Wan2.1-I2V-14B-480P"}
TOKENIZER_DIR=${TOKENIZER_DIR:-"$DREAMZERO_ROOT/checkpoints/umt5-xxl"}
# =============================================

# ============ AUTO-DOWNLOAD WEIGHTS ============
if [ ! -d "$WAN22_CKPT_DIR" ] || [ -z "$(ls -A "$WAN22_CKPT_DIR" 2>/dev/null)" ]; then
    echo "Wan2.2-TI2V-5B not found at $WAN22_CKPT_DIR. Downloading from HuggingFace..."
    huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir "$WAN22_CKPT_DIR"
fi

if [ ! -d "$TOKENIZER_DIR" ] || [ -z "$(ls -A "$TOKENIZER_DIR" 2>/dev/null)" ]; then
    echo "umt5-xxl tokenizer not found at $TOKENIZER_DIR. Downloading from HuggingFace..."
    huggingface-cli download google/umt5-xxl --local-dir "$TOKENIZER_DIR"
fi

if [ ! -f "$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" ]; then
    echo "Image encoder not found. Downloading Wan2.1-I2V-14B-480P (for CLIP only)..."
    huggingface-cli download Wan-AI/Wan2.1-I2V-14B-480P --local-dir "$IMAGE_ENCODER_DIR"
fi
# ================================================

if [ ! -d "$DROID_DATA_ROOT" ]; then
    echo "ERROR: DROID dataset not found at $DROID_DATA_ROOT"
    echo "Download with: huggingface-cli download GEAR-Dreams/DreamZero-DROID-Data --repo-type dataset --local-dir $DROID_DATA_ROOT"
    exit 1
fi

EXPERIMENT_PY="$DREAMZERO_ROOT/groot/vla/experiment/experiment.py"
if [ ! -f "$EXPERIMENT_PY" ]; then
    echo "ERROR: Not found: $EXPERIMENT_PY"
    exit 1
fi
PYTHON_311="/usr/bin/python3.11"
if [ -x "$PYTHON_311" ]; then
    if [ -n "${FIX_NUMPY_IN_SCRIPT:-}" ]; then
        "$PYTHON_311" -m pip install "numpy==1.26.4" --force-reinstall -q 2>/dev/null || true
    fi
    RUN_CMD=( "$PYTHON_311" -m torch.distributed.run --nproc_per_node "$NUM_GPUS" --standalone "$EXPERIMENT_PY" )
    echo "Using image Python 3.11: $PYTHON_311"
else
    RUN_CMD=( python3 -m torch.distributed.run --nproc_per_node "$NUM_GPUS" --standalone "$EXPERIMENT_PY" )
    echo "Using: $(command -v python3)"
fi
cd "$DREAMZERO_ROOT"

FSDP_OPTIONS="full_shard auto_wrap"
if [ "$FSDP_CPU_OFFLOAD" = "true" ]; then
    FSDP_OPTIONS="full_shard offload auto_wrap"
fi

# Full fine-tune: train_architecture=full, save_lora_only=false.
# Default to FSDP2 with HF-managed activation checkpointing on Wan blocks. The
# older pre-FSDP checkpoint_wrapper path is still wired for experiments, but is
# disabled by default because it conflicts with HF/Accelerate FSDP1 hooks.
"${RUN_CMD[@]}" \
    report_to=wandb \
    data=dreamzero/droid_relative_wan22 \
    wandb_project=dreamzero \
    train_architecture=full \
    num_frames=33 \
    action_horizon=24 \
    num_views=3 \
    model=dreamzero/vla \
    model/dreamzero/action_head=wan_flow_matching_action_tf_wan22 \
    use_gradient_checkpointing=$DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING \
    use_fine_grained_gradient_checkpointing=$DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING \
    use_pre_fsdp_block_checkpointing=$DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING \
    pre_fsdp_checkpoint_impl=$DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL \
    model/dreamzero/transform=dreamzero_cotrain \
    num_frame_per_block=2 \
    num_action_per_block=24 \
    num_state_per_block=1 \
    seed=42 \
    gradient_checkpointing=false \
    training_args.learning_rate=1e-5 \
    fsdp="$FSDP_OPTIONS" \
    fsdp_config="{fsdp_version:$FSDP_VERSION,transformer_layer_cls_to_wrap:$FSDP_TRANSFORMER_LAYER_CLS,state_dict_type:FULL_STATE_DICT,backward_prefetch:$FSDP_BACKWARD_PREFETCH,forward_prefetch:false,use_orig_params:$FSDP_USE_ORIG_PARAMS,sync_module_states:true,cpu_ram_efficient_loading:false,activation_checkpointing:$FSDP_ACTIVATION_CHECKPOINTING}" \
    save_steps=1000 \
    training_args.warmup_ratio=0.05 \
    output_dir=$OUTPUT_DIR \
    skip_if_model_ready=$SKIP_IF_MODEL_READY \
    per_device_train_batch_size=$PER_DEVICE_BS \
    global_batch_size=$GLOBAL_BATCH_SIZE \
    max_steps=$MAX_STEPS \
    max_grad_norm=$MAX_GRAD_NORM \
    dataset_shard_sampling_rate=$DATASET_SHARD_SAMPLING_RATE \
    weight_decay=1e-5 \
    save_total_limit=10 \
    upload_checkpoints=false \
    bf16=true \
    tf32=true \
    eval_bf16=true \
    dataloader_pin_memory=true \
    dataloader_num_workers=4 \
    image_resolution_width=320 \
    image_resolution_height=160 \
    save_lora_only=false \
    max_chunk_size=4 \
    save_strategy=steps \
    droid_data_root=$DROID_DATA_ROOT \
    dit_version=$WAN22_CKPT_DIR \
    text_encoder_pretrained_path=$WAN22_CKPT_DIR/models_t5_umt5-xxl-enc-bf16.pth \
    image_encoder_pretrained_path=$IMAGE_ENCODER_DIR/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
    vae_pretrained_path=$WAN22_CKPT_DIR/Wan2.2_VAE.pth \
    tokenizer_path=$TOKENIZER_DIR
