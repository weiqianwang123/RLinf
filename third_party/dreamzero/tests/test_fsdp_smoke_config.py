from pathlib import Path
import sys

import yaml
from omegaconf import OmegaConf
import torch
from transformers import TrainingArguments


DREAMZERO_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = DREAMZERO_ROOT.parents[1]
sys.path.insert(0, str(DREAMZERO_ROOT))

from groot.vla.model.dreamzero.modules.wan_video_image_encoder import (  # noqa: E402
    _reshape_scalar_clip_state_dict,
)

FSDP_SCRIPT = DREAMZERO_ROOT / "scripts/train/droid_training_full_finetune_wan22_fsdp.sh"
FSDP_JOB = DREAMZERO_ROOT / "jobs/cluster_train_wan22_full_fsdp_100.yaml"
FSDP_NOAC_JOB = DREAMZERO_ROOT / "jobs/cluster_train_wan22_full_fsdp2_noac_100.yaml"
FSDP_CPUOFFLOAD_JOB = (
    DREAMZERO_ROOT / "jobs/cluster_train_wan22_full_fsdp2_ac_cpuoffload_100.yaml"
)
FULL_ZERO2_NOOFFLOAD_JOB = (
    DREAMZERO_ROOT / "jobs/cluster_train_wan22_full_zero2_nooffload_100.yaml"
)
FULL_DROID_FSDP_AC_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_train_wan22_5b_base_full_droid_fsdp2_ac_100k.yaml"
)
FULL_DROID_FSDP_AC_GB16_5K_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_train_wan22_5b_base_full_droid_fsdp2_ac_gb16_5k.yaml"
)
RUNTIME_REQUIREMENTS = DREAMZERO_ROOT / "requirements-cluster-runtime.txt"
RUNTIME_VERIFIER = DREAMZERO_ROOT / "scripts/cluster/verify_cluster_runtime.py"
PYPROJECT = DREAMZERO_ROOT / "pyproject.toml"
CONF = DREAMZERO_ROOT / "groot/vla/configs/conf.yaml"
BASE_TRAINER_PY = DREAMZERO_ROOT / "groot/vla/experiment/base.py"
BASE_VLA_PY = DREAMZERO_ROOT / "groot/vla/model/dreamzero/base_vla.py"
WAN_ACTION_HEAD_CONF = (
    DREAMZERO_ROOT
    / "groot/vla/configs/model/dreamzero/action_head/wan_flow_matching_action_tf.yaml"
)
WAN_ACTION_HEAD_PY = (
    DREAMZERO_ROOT / "groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py"
)
WAN_DIT_PY = (
    DREAMZERO_ROOT / "groot/vla/model/dreamzero/modules/wan_video_dit_action_casual_chunk.py"
)
BASE_EXPERIMENT = DREAMZERO_ROOT / "groot/vla/experiment/base.py"


def test_training_arguments_accept_dreamzero_fsdp_config(tmp_path):
    args = TrainingArguments(
        output_dir=str(tmp_path),
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "fsdp_version": 2,
            "transformer_layer_cls_to_wrap": "CausalWanAttentionBlock",
            "state_dict_type": "FULL_STATE_DICT",
            "backward_prefetch": "NO_PREFETCH",
            "forward_prefetch": False,
            "use_orig_params": True,
            "sync_module_states": True,
            "cpu_ram_efficient_loading": False,
            "activation_checkpointing": True,
        },
    )

    assert [option.value for option in args.fsdp] == ["full_shard", "auto_wrap"]
    assert args.fsdp_config["version"] == 2
    assert args.fsdp_config["transformer_layer_cls_to_wrap"] == [
        "CausalWanAttentionBlock"
    ]
    assert args.fsdp_config["state_dict_type"] == "FULL_STATE_DICT"
    assert args.fsdp_config["activation_checkpointing"] is True


def test_training_arguments_accept_dreamzero_fsdp_cpu_offload_config(tmp_path):
    args = TrainingArguments(
        output_dir=str(tmp_path),
        fsdp="full_shard offload auto_wrap",
        fsdp_config={
            "fsdp_version": 2,
            "transformer_layer_cls_to_wrap": "CausalWanAttentionBlock",
            "state_dict_type": "FULL_STATE_DICT",
            "activation_checkpointing": True,
            "use_orig_params": True,
        },
    )

    assert [option.value for option in args.fsdp] == [
        "full_shard",
        "offload",
        "auto_wrap",
    ]
    assert args.fsdp_config["version"] == 2
    assert args.fsdp_config["activation_checkpointing"] is True


def test_base_hydra_config_exposes_fsdp_fields():
    cfg = yaml.safe_load(CONF.read_text())

    assert cfg["fsdp"] == ""
    assert cfg["fsdp_config"] is None
    assert cfg["skip_if_model_ready"] is False
    assert cfg["max_grad_norm"] == 1.0
    assert cfg["training_args"]["fsdp"] == "${fsdp}"
    assert cfg["training_args"]["fsdp_config"] == "${fsdp_config}"
    assert cfg["training_args"]["max_grad_norm"] == "${max_grad_norm}"
    assert cfg["training_args"]["deepspeed"] == ""


def test_final_model_skip_is_opt_in():
    text = BASE_EXPERIMENT.read_text()

    assert 'cfg.get("skip_if_model_ready", False)' in text
    assert "skip_if_model_ready=false" in text
    assert "Starting training without resuming" in text
    assert "resume_from_checkpoint = False" in text


def test_base_hydra_config_allows_fsdp_config_override():
    cfg = OmegaConf.create(yaml.safe_load(CONF.read_text()))
    OmegaConf.set_struct(cfg, True)

    OmegaConf.update(
        cfg,
        "fsdp_config",
        {
            "fsdp_version": 2,
            "transformer_layer_cls_to_wrap": "CausalWanAttentionBlock",
            "state_dict_type": "FULL_STATE_DICT",
            "backward_prefetch": "NO_PREFETCH",
            "forward_prefetch": False,
            "use_orig_params": True,
            "sync_module_states": True,
            "cpu_ram_efficient_loading": False,
            "activation_checkpointing": True,
        },
        merge=True,
    )

    assert cfg.fsdp_config.fsdp_version == 2
    assert cfg.fsdp_config.transformer_layer_cls_to_wrap == "CausalWanAttentionBlock"
    assert cfg.fsdp_config.state_dict_type == "FULL_STATE_DICT"
    assert cfg.fsdp_config.activation_checkpointing is True


def test_clip_scalar_checkpoint_params_are_reshaped_for_fsdp():
    state_dict = {
        "log_scale": torch.tensor(1.0),
        "logit_bias": torch.tensor(0.5),
        "visual.patch_embedding.weight": torch.ones(1, 1, 1, 1),
    }

    converted = _reshape_scalar_clip_state_dict(state_dict)

    assert converted["log_scale"].shape == (1,)
    assert converted["logit_bias"].shape == (1,)
    assert converted["visual.patch_embedding.weight"].shape == (1, 1, 1, 1)


def test_wan_action_head_checkpointing_is_hydra_overridable():
    cfg = yaml.safe_load(WAN_ACTION_HEAD_CONF.read_text())

    assert cfg["use_gradient_checkpointing"] is True
    assert cfg["use_fine_grained_gradient_checkpointing"] is False
    assert cfg["use_pre_fsdp_block_checkpointing"] is False
    assert cfg["pre_fsdp_checkpoint_impl"] == "REENTRANT"
    assert (
        cfg["action_head_cfg"]["config"]["use_gradient_checkpointing"]
        == "${use_gradient_checkpointing}"
    )
    assert (
        cfg["action_head_cfg"]["config"]["use_fine_grained_gradient_checkpointing"]
        == "${use_fine_grained_gradient_checkpointing}"
    )
    assert (
        cfg["action_head_cfg"]["config"]["use_pre_fsdp_block_checkpointing"]
        == "${use_pre_fsdp_block_checkpointing}"
    )
    assert (
        cfg["action_head_cfg"]["config"]["pre_fsdp_checkpoint_impl"]
        == "${pre_fsdp_checkpoint_impl}"
    )


def test_wan_action_head_applies_checkpointing_to_backbone():
    text = WAN_ACTION_HEAD_PY.read_text()

    assert 'hasattr(self.model, "gradient_checkpointing")' in text
    assert "self.model.gradient_checkpointing = self.use_gradient_checkpointing" in text
    assert "self.model._set_fine_grained_gradient_checkpointing" in text
    assert "self.model._set_pre_fsdp_block_checkpointing" in text
    assert "self.pre_fsdp_checkpoint_impl" in text


def test_full_checkpoint_load_skips_individual_component_loading():
    base_vla_text = BASE_VLA_PY.read_text()
    action_head_text = WAN_ACTION_HEAD_PY.read_text()

    assert "action_head skip_component_loading enabled (set to True)" in base_vla_text
    assert "action_head_inner_cfg['skip_component_loading'] = True" in base_vla_text
    assert "from accelerate import init_empty_weights" in base_vla_text
    assert "_reshape_scalar_clip_state_dict" in base_vla_text
    assert "with init_empty_weights():" in base_vla_text
    assert "assign=True" in base_vla_text
    assert "Checkpoint did not materialize all model tensors after meta init" in base_vla_text
    assert "if config.skip_component_loading:" in action_head_text
    assert "Skipping individual component loading (loading from full pretrained model)" in action_head_text
    assert "else:\n            text_enc_path = ensure_file(" in action_head_text
    assert "WANPolicyHead init: instantiating diffusion_model" in action_head_text


def test_wan_action_head_casts_vae_inputs_to_vae_dtype():
    text = WAN_ACTION_HEAD_PY.read_text()

    assert "def _prepare_vae_input(self, tensor):" in text
    assert "vae_param = next(iter(self.vae.parameters()), None)" in text
    assert "tensor.to(device=vae_param.device, dtype=vae_param.dtype)" in text
    assert "input_video = self._prepare_vae_input(input_video)" in text
    assert "image_input = self._prepare_vae_input(image_input)" in text
    assert "dtype=image_input.dtype" in text
    assert "device=image_input.device" in text
    assert "image = self.encode_video(" in text


def test_wan_training_path_unpacks_block_tuple_without_internal_checkpointing():
    text = WAN_DIT_PY.read_text()

    assert "x, updated_kv_cache = block(x, **kwargs)" in text
    assert "assert updated_kv_cache is None" in text


def test_wan_block_uses_tensor_only_fine_grained_checkpointing():
    text = WAN_DIT_PY.read_text()

    assert "self.fine_grained_gradient_checkpointing = False" in text
    assert "use_fine_grained_checkpointing = (" in text
    assert "def self_attn_forward(hidden_states, e0, e1):" in text
    assert "def cross_attn_ffn(hidden_states, context_states, e3, e4, e5):" in text
    assert "torch.utils.checkpoint.checkpoint(" in text
    assert "self._set_fine_grained_gradient_checkpointing" in text


def test_wan_model_wraps_blocks_before_fsdp_checkpointing():
    text = WAN_DIT_PY.read_text()

    assert 'def _set_pre_fsdp_block_checkpointing(self, value=False, checkpoint_impl="REENTRANT"):' in text
    assert "CheckpointWrapper" in text
    assert "checkpoint_wrapper(" in text
    assert "CheckpointImpl[checkpoint_impl.upper()]" in text
    assert "checkpoint_impl=checkpoint_impl" in text


def test_base_trainer_logs_wandb_comparable_gpu_memory_metrics():
    text = BASE_TRAINER_PY.read_text()

    assert "torch.cuda.reset_peak_memory_stats()" in text
    assert "torch.cuda.max_memory_allocated(device)" in text
    assert "torch.cuda.max_memory_reserved(device)" in text
    assert 'gpu_metrics[f"train/gpu_{metric_name}"]' in text
    assert 'gpu_metrics[f"train/gpu_{metric_name}_max"]' in text
    assert 'gpu_metrics[f"train/gpu_rank_{rank}_{metric_name}"]' in text
    assert '"peak_allocated_gib"' in text
    assert '"peak_reserved_gib"' in text
    assert '"step_time_s"' in text
    assert '"elapsed_time_s"' in text
    assert "self.log(gpu_metrics)" in text


def test_fsdp_script_uses_fsdp_not_deepspeed():
    text = FSDP_SCRIPT.read_text()

    assert 'FSDP_OPTIONS="full_shard auto_wrap"' in text
    assert 'FSDP_OPTIONS="full_shard offload auto_wrap"' in text
    assert 'fsdp="$FSDP_OPTIONS"' in text
    assert "FSDP_VERSION=${FSDP_VERSION:-2}" in text
    assert "FSDP_CPU_OFFLOAD=${FSDP_CPU_OFFLOAD:-false}" in text
    assert (
        "FSDP_TRANSFORMER_LAYER_CLS="
        "${FSDP_TRANSFORMER_LAYER_CLS:-CausalWanAttentionBlock}"
    ) in text
    assert "transformer_layer_cls_to_wrap:$FSDP_TRANSFORMER_LAYER_CLS" in text
    assert "fsdp_version:$FSDP_VERSION" in text
    assert "state_dict_type:FULL_STATE_DICT" in text
    assert "activation_checkpointing:$FSDP_ACTIVATION_CHECKPOINTING" in text
    assert "FSDP_ACTIVATION_CHECKPOINTING=${FSDP_ACTIVATION_CHECKPOINTING:-true}" in text
    assert (
        "DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING="
        "${DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING:-false}"
    ) in text
    assert (
        "DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING="
        "${DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING:-false}"
    ) in text
    assert (
        "DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING="
        "${DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING:-false}"
    ) in text
    assert "DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL=${DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL:-REENTRANT}" in text
    assert "FSDP_BACKWARD_PREFETCH=${FSDP_BACKWARD_PREFETCH:-NO_PREFETCH}" in text
    assert "FSDP_USE_ORIG_PARAMS=${FSDP_USE_ORIG_PARAMS:-true}" in text
    assert "ERROR: FSDP_CPU_OFFLOAD must be true or false" in text
    assert "gradient_checkpointing=false" in text
    assert "training_args.deepspeed" not in text
    assert "DEEPSPEED_CFG" not in text
    assert "train_architecture=full" in text
    assert "use_gradient_checkpointing=$DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING" in text
    assert (
        "use_fine_grained_gradient_checkpointing="
        "$DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"
    ) in text
    assert (
        "use_pre_fsdp_block_checkpointing="
        "$DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"
    ) in text
    assert "pre_fsdp_checkpoint_impl=$DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL" in text
    assert "save_lora_only=false" in text
    assert "per_device_train_batch_size=$PER_DEVICE_BS" in text
    assert "global_batch_size=$GLOBAL_BATCH_SIZE" in text
    assert "max_steps=$MAX_STEPS" in text
    assert "MAX_GRAD_NORM=${MAX_GRAD_NORM:-1.0}" in text
    assert "max_grad_norm=$MAX_GRAD_NORM" in text
    assert "DATASET_SHARD_SAMPLING_RATE=${DATASET_SHARD_SAMPLING_RATE:-0.1}" in text
    assert "dataset_shard_sampling_rate=$DATASET_SHARD_SAMPLING_RATE" in text


def test_cluster_job_points_to_baidu_fsdp_smoke():
    job = yaml.safe_load(FSDP_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 4
    assert task["num_gpus"] == 4
    assert env["NUM_GPUS"] == "4"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "4"
    assert env["MAX_STEPS"] == "100"
    assert env["MAX_GRAD_NORM"] == "1.0"
    assert env["SKIP_IF_MODEL_READY"] == "false"
    assert env["FSDP_VERSION"] == "2"
    assert env["FSDP_ACTIVATION_CHECKPOINTING"] == "true"
    assert env["DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_PRE_FSDP_CHECKPOINT_IMPL"] == "REENTRANT"
    assert env["FSDP_TRANSFORMER_LAYER_CLS"] == "CausalWanAttentionBlock"
    assert env["FSDP_BACKWARD_PREFETCH"] == "NO_PREFETCH"
    assert env["FSDP_USE_ORIG_PARAMS"] == "true"
    assert env["FSDP_CPU_OFFLOAD"] == "false"
    assert env["FSDP_IGNORED_MODULES"] == r"action_head\.(text_encoder|image_encoder|vae)"
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_fsdp2_ac_100"
    )
    assert "bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh" in cmd
    assert "python scripts/cluster/verify_cluster_runtime.py" in cmd
    assert "MAX_GRAD_NORM=$MAX_GRAD_NORM" in cmd
    assert "SKIP_IF_MODEL_READY=$SKIP_IF_MODEL_READY" in cmd
    assert "FSDP_CPU_OFFLOAD=$FSDP_CPU_OFFLOAD" in cmd
    assert "FSDP_IGNORED_MODULES=$FSDP_IGNORED_MODULES" in cmd
    assert "diffusion_pytorch_model-00001-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00002-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00003-of-00003.safetensors" in cmd


def test_cluster_job_points_to_baidu_fsdp2_noac_baseline():
    job = yaml.safe_load(FSDP_NOAC_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 4
    assert task["num_gpus"] == 4
    assert env["NUM_GPUS"] == "4"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "4"
    assert env["MAX_STEPS"] == "100"
    assert env["MAX_GRAD_NORM"] == "1.0"
    assert env["SKIP_IF_MODEL_READY"] == "false"
    assert env["FSDP_VERSION"] == "2"
    assert env["FSDP_ACTIVATION_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"] == "false"
    assert env["FSDP_TRANSFORMER_LAYER_CLS"] == "CausalWanAttentionBlock"
    assert env["FSDP_CPU_OFFLOAD"] == "false"
    assert env["FSDP_IGNORED_MODULES"] == r"action_head\.(text_encoder|image_encoder|vae)"
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_fsdp2_noac_100"
    )
    assert "bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh" in cmd
    assert "python scripts/cluster/verify_cluster_runtime.py" in cmd
    assert "MAX_GRAD_NORM=$MAX_GRAD_NORM" in cmd
    assert "SKIP_IF_MODEL_READY=$SKIP_IF_MODEL_READY" in cmd
    assert "FSDP_CPU_OFFLOAD=$FSDP_CPU_OFFLOAD" in cmd
    assert "FSDP_IGNORED_MODULES=$FSDP_IGNORED_MODULES" in cmd


def test_cluster_job_points_to_baidu_fsdp2_ac_cpuoffload_smoke():
    job = yaml.safe_load(FSDP_CPUOFFLOAD_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 4
    assert task["num_gpus"] == 4
    assert env["NUM_GPUS"] == "4"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "4"
    assert env["MAX_STEPS"] == "100"
    assert env["MAX_GRAD_NORM"] == "0.0"
    assert env["SKIP_IF_MODEL_READY"] == "false"
    assert env["FSDP_VERSION"] == "2"
    assert env["FSDP_ACTIVATION_CHECKPOINTING"] == "true"
    assert env["FSDP_CPU_OFFLOAD"] == "true"
    assert env["DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"] == "false"
    assert env["FSDP_TRANSFORMER_LAYER_CLS"] == "CausalWanAttentionBlock"
    assert env["FSDP_IGNORED_MODULES"] == r"action_head\.(text_encoder|image_encoder|vae)"
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_fsdp2_ac_cpuoffload_100"
    )
    assert "dreamzero-wan22-5b-full-fsdp2-ac-cpuoffload-100step" in task["name"]
    assert "bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh" in cmd
    assert "python scripts/cluster/verify_cluster_runtime.py" in cmd
    assert "MAX_GRAD_NORM=$MAX_GRAD_NORM" in cmd
    assert "FSDP_CPU_OFFLOAD=$FSDP_CPU_OFFLOAD" in cmd
    assert "diffusion_pytorch_model-00001-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00002-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00003-of-00003.safetensors" in cmd


def test_cluster_job_points_to_baidu_original_zero2_nooffload_smoke():
    job = yaml.safe_load(FULL_ZERO2_NOOFFLOAD_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 4
    assert task["num_gpus"] == 4
    assert env["NUM_GPUS"] == "4"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "4"
    assert env["MAX_STEPS"] == "100"
    assert env["SKIP_IF_MODEL_READY"] == "false"
    assert env["DEEPSPEED_CFG"] == "zero2"
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_full_finetune_zero2_nooffload_100"
    )
    assert "dreamzero-wan22-5b-full-zero2-nooffload-100step" in task["name"]
    assert "bash scripts/train/droid_training_full_finetune_wan22.sh" in cmd
    assert "python scripts/cluster/verify_cluster_runtime.py" in cmd
    assert 'grep -q "offload_optimizer"' in cmd
    assert "expected no offload" in cmd
    assert "DEEPSPEED_CFG=$DEEPSPEED_CFG" in cmd
    assert "diffusion_pytorch_model-00001-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00002-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00003-of-00003.safetensors" in cmd


def test_cluster_job_points_to_baidu_full_droid_fsdp2_ac():
    job = yaml.safe_load(FULL_DROID_FSDP_AC_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 8
    assert task["num_gpus"] == 8
    assert task["timeout"] == 604800
    assert env["NUM_GPUS"] == "8"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "128"
    assert env["MAX_STEPS"] == "100000"
    assert env["MAX_GRAD_NORM"] == "1.0"
    assert env["DATASET_SHARD_SAMPLING_RATE"] == "1.0"
    assert env["SKIP_IF_MODEL_READY"] == "true"
    assert env["FSDP_VERSION"] == "2"
    assert env["FSDP_ACTIVATION_CHECKPOINTING"] == "true"
    assert env["FSDP_CPU_OFFLOAD"] == "false"
    assert env["DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"] == "false"
    assert env["FSDP_TRANSFORMER_LAYER_CLS"] == "CausalWanAttentionBlock"
    assert env["FSDP_IGNORED_MODULES"] == r"action_head\.(text_encoder|image_encoder|vae)"
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_5b_base_full_fsdp2_ac_100k"
    )
    assert "dreamzero-wan22-5b-base-full-droid-fsdp2-ac-100k" in task["name"]
    assert "bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh" in cmd
    assert "python scripts/cluster/verify_cluster_runtime.py" in cmd
    assert "MAX_GRAD_NORM=$MAX_GRAD_NORM" in cmd
    assert "DATASET_SHARD_SAMPLING_RATE=$DATASET_SHARD_SAMPLING_RATE" in cmd
    assert "SKIP_IF_MODEL_READY=$SKIP_IF_MODEL_READY" in cmd
    assert "FSDP_CPU_OFFLOAD=$FSDP_CPU_OFFLOAD" in cmd
    assert "FSDP_IGNORED_MODULES=$FSDP_IGNORED_MODULES" in cmd
    assert "diffusion_pytorch_model-00001-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00002-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00003-of-00003.safetensors" in cmd


def test_cluster_job_points_to_baidu_full_droid_fsdp2_ac_gb16_5k():
    job = yaml.safe_load(FULL_DROID_FSDP_AC_GB16_5K_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 8
    assert task["num_gpus"] == 8
    assert task["timeout"] == 172800
    assert env["NUM_GPUS"] == "8"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "16"
    assert env["MAX_STEPS"] == "5000"
    assert env["MAX_GRAD_NORM"] == "1.0"
    assert env["DATASET_SHARD_SAMPLING_RATE"] == "1.0"
    assert env["SKIP_IF_MODEL_READY"] == "true"
    assert env["FSDP_VERSION"] == "2"
    assert env["FSDP_ACTIVATION_CHECKPOINTING"] == "true"
    assert env["FSDP_CPU_OFFLOAD"] == "false"
    assert env["DREAMZERO_INTERNAL_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_FINE_GRAINED_GRADIENT_CHECKPOINTING"] == "false"
    assert env["DREAMZERO_PRE_FSDP_BLOCK_CHECKPOINTING"] == "false"
    assert env["FSDP_TRANSFORMER_LAYER_CLS"] == "CausalWanAttentionBlock"
    assert env["FSDP_IGNORED_MODULES"] == r"action_head\.(text_encoder|image_encoder|vae)"
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_wan22_5b_base_full_fsdp2_ac_gb16_5k"
    )
    assert "dreamzero-wan22-5b-base-full-droid-fsdp2-ac-gb16-5k" in task["name"]
    assert "bash scripts/train/droid_training_full_finetune_wan22_fsdp.sh" in cmd
    assert "python scripts/cluster/verify_cluster_runtime.py" in cmd
    assert "MAX_GRAD_NORM=$MAX_GRAD_NORM" in cmd
    assert "DATASET_SHARD_SAMPLING_RATE=$DATASET_SHARD_SAMPLING_RATE" in cmd
    assert "SKIP_IF_MODEL_READY=$SKIP_IF_MODEL_READY" in cmd
    assert "FSDP_CPU_OFFLOAD=$FSDP_CPU_OFFLOAD" in cmd
    assert "FSDP_IGNORED_MODULES=$FSDP_IGNORED_MODULES" in cmd
    assert "diffusion_pytorch_model-00001-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00002-of-00003.safetensors" in cmd
    assert "diffusion_pytorch_model-00003-of-00003.safetensors" in cmd


def test_cluster_runtime_pins_and_verifier_check_fsdp2():
    requirements = RUNTIME_REQUIREMENTS.read_text().splitlines()
    verifier = RUNTIME_VERIFIER.read_text()
    pyproject = PYPROJECT.read_text()

    assert "accelerate==1.13.0" in requirements
    assert "huggingface_hub==0.34.0" in requirements
    assert "tokenizers==0.22.2" in requirements
    assert "transformers==4.56.0" in requirements
    assert "websockets==15.0.1" in requirements
    assert '"huggingface_hub==0.34.0"' in pyproject
    assert '"transformers==4.56.0"' in pyproject
    assert '"websockets==15.0.1"' in pyproject
    assert '"accelerate": "1.13.0"' in verifier
    assert '"huggingface_hub": "0.34.0"' in verifier
    assert '"tokenizers": "0.22.2"' in verifier
    assert '"transformers": "4.56.0"' in verifier
    assert '"websockets": "15.0.1"' in verifier
    assert '"websockets.asyncio.server"' in verifier
    assert "torch.distributed._composable.fsdp" in verifier
    assert "FSDPModule" in verifier
    assert '"fsdp_version": 2' in verifier
    assert 'parsed_config.get("version") != 2' in verifier
