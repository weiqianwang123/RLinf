from pathlib import Path

import yaml


DREAMZERO_ROOT = Path(__file__).resolve().parents[1]
RLINF_ROOT = DREAMZERO_ROOT / "third_party/RLinf"
RLINF_CONFIG = DREAMZERO_ROOT / "configs/rlinf/droid_sft_dreamzero_5b_gb16_5k.yaml"
RLINF_BS1_GB32_CONFIG = (
    DREAMZERO_ROOT / "configs/rlinf/droid_sft_dreamzero_5b_bs1_gb32_5k.yaml"
)
RLINF_160X320_BS4_GB64_20K_CONFIG = (
    DREAMZERO_ROOT
    / "configs/rlinf/droid_sft_dreamzero_5b_160x320_bs4_gb64_20k.yaml"
)
RLINF_LIBERO_CONFIG = DREAMZERO_ROOT / "configs/rlinf/libero_sft_dreamzero_5b.yaml"
RLINF_WRAPPER = DREAMZERO_ROOT / "scripts/train/rlinf_dreamzero_wan22_sft.sh"
RLINF_LIBERO_WRAPPER = (
    DREAMZERO_ROOT / "scripts/train/rlinf_dreamzero_wan22_libero_sft.sh"
)
RLINF_LIBERO_EVAL_WRAPPER = (
    DREAMZERO_ROOT / "scripts/eval/rlinf_dreamzero_wan22_libero_eval.sh"
)
RLINF_JOB = DREAMZERO_ROOT / "jobs/cluster_train_rlinf_wan22_5b_droid_gb16_5k.yaml"
RLINF_BS1_GB32_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_train_rlinf_wan22_5b_droid_bs1_gb32_5k.yaml"
)
RLINF_160X320_BS4_GB64_20K_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_train_rlinf_wan22_5b_droid_160x320_bs4_gb64_20k.yaml"
)
RLINF_LIBERO_JOB = (
    DREAMZERO_ROOT / "jobs/cluster_train_rlinf_wan22_5b_libero_original_50k.yaml"
)
RLINF_LIBERO_STEP9000_EVAL_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_eval_rlinf_wan22_5b_libero_step9000_one_episode.yaml"
)
RLINF_COMPARE_JOB = (
    DREAMZERO_ROOT / "jobs/cluster_train_rlinf_wan22_5b_droid_full100_compare.yaml"
)
RLINF_SIM_EVAL_WRAPPER = DREAMZERO_ROOT / "eval_utils/cluster_sim_eval_wan22.py"
RLINF_SIM_EVAL_JOB = (
    DREAMZERO_ROOT / "jobs/cluster_sim_eval_rlinf_wan22_5b_bs1_gb32_5k.yaml"
)
RLINF_SMOKE_WRAPPER = DREAMZERO_ROOT / "eval_utils/cluster_smoke_wan22.py"
RLINF_SMOKE_JOB = (
    DREAMZERO_ROOT / "jobs/cluster_smoke_rlinf_wan22_5b_bs1_gb32_5k.yaml"
)
RLINF_160X320_BS4_GB64_STEP1000_SMOKE_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_smoke_rlinf_wan22_5b_160x320_bs4_gb64_step1000.yaml"
)
RLINF_160X320_BS4_GB64_STEP2000_SMOKE_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_smoke_rlinf_wan22_5b_160x320_bs4_gb64_step2000.yaml"
)
RLINF_160X320_BS4_GB64_STEP3000_SMOKE_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_smoke_rlinf_wan22_5b_160x320_bs4_gb64_step3000.yaml"
)
RLINF_160X320_BS4_GB64_STEP15000_SMOKE_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_smoke_rlinf_wan22_5b_160x320_bs4_gb64_step15000.yaml"
)
RLINF_160X320_BS4_GB64_STEP18000_SMOKE_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_smoke_rlinf_wan22_5b_160x320_bs4_gb64_step18000.yaml"
)
RLINF_160X320_BS4_GB64_STEP20000_SMOKE_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_smoke_rlinf_wan22_5b_160x320_bs4_gb64_step20000.yaml"
)
RLINF_160X320_BS4_GB64_STEP20000_DROID_OPEN_LOOP_JOB = (
    DREAMZERO_ROOT
    / "jobs/cluster_droid_open_loop_rlinf_wan22_5b_160x320_bs4_gb64_step20000.yaml"
)
RLINF_DROID_OPEN_LOOP_WRAPPER = DREAMZERO_ROOT / "eval_utils/cluster_droid_open_loop_wan22.py"
RLINF_DROID_OPEN_LOOP_CLIENT = DREAMZERO_ROOT / "eval_utils/droid_open_loop_client.py"
DREAMZERO_14B_DROID_OPEN_LOOP_JOB = DREAMZERO_ROOT / "jobs/cluster_droid_open_loop_14b.yaml"
DREAMZERO_14B_DROID_OPEN_LOOP_WRAPPER = DREAMZERO_ROOT / "eval_utils/cluster_droid_open_loop_14b.py"
DREAMZERO_14B_SERVER = DREAMZERO_ROOT / "socket_test_optimized_AR.py"
RLINF_REQUIREMENTS = DREAMZERO_ROOT / "requirements-rlinf-dreamzero-runtime.txt"
RLINF_CLUSTER = RLINF_ROOT / "rlinf/scheduler/cluster/cluster.py"
RLINF_NODE = RLINF_ROOT / "rlinf/scheduler/cluster/node.py"
RLINF_FSDP_SFT_WORKER = RLINF_ROOT / "rlinf/workers/sft/fsdp_sft_worker.py"
RLINF_METADATA_TOOL = RLINF_ROOT / "toolkits/lerobot/generate_dreamzero_metadata.py"
RLINF_LIBERO_TRANSFORM = (
    RLINF_ROOT / "rlinf/data/datasets/dreamzero/data_transforms/libero_sim.py"
)
RLINF_DREAMZERO_POLICY = (
    RLINF_ROOT / "rlinf/models/embodiment/dreamzero/dreamzero_policy.py"
)
WAN_ACTION_HEAD = (
    DREAMZERO_ROOT
    / "groot/vla/model/dreamzero/action_head/wan_flow_matching_action_tf.py"
)


def test_rlinf_is_vendored_with_dreamzero_sources():
    assert (RLINF_ROOT / "LICENSE").is_file()
    assert (RLINF_ROOT / "pyproject.toml").is_file()
    assert (RLINF_ROOT / "examples/sft/train_vla_sft.py").is_file()
    assert (
        RLINF_ROOT / "examples/sft/config/model/dreamzero_5b.yaml"
    ).is_file()
    assert (
        RLINF_ROOT / "rlinf/models/embodiment/dreamzero/dreamzero_policy.py"
    ).is_file()
    assert (
        RLINF_ROOT
        / "rlinf/models/embodiment/dreamzero/patch/wan_causal_model_forward_train.py"
    ).is_file()
    assert (
        RLINF_ROOT / "rlinf/data/datasets/dreamzero/dataloader.py"
    ).is_file()
    assert not (RLINF_ROOT / ".git").exists()


def test_rlinf_dreamzero_config_uses_wan22_5b_droid_gb16_5k():
    cfg = yaml.safe_load(RLINF_CONFIG.read_text())

    assert cfg["cluster"]["component_placement"]["actor"] == "all"
    assert cfg["runner"]["task_type"] == "sft"
    assert cfg["runner"]["max_steps"] == 5000
    assert cfg["runner"]["save_interval"] == 5000
    assert cfg["data"]["train_data_paths"] == "${oc.env:DROID_DATA_ROOT}"
    assert cfg["data"]["sampling_mode"] == "multi_anchor"
    assert cfg["data"]["video_backend"] == "pyav"

    actor = cfg["actor"]
    model = actor["model"]
    fsdp = actor["fsdp_config"]
    assert actor["micro_batch_size"] == 1
    assert actor["global_batch_size"] == 16
    assert model["model_type"] == "dreamzero"
    assert model["precision"] == "bf16"
    assert model["model_path"] is None
    assert model["diffusion_model_pretrained_path"] == "${oc.env:WAN22_CKPT_DIR}"
    assert model["metadata_json_path"] == "${oc.env:DREAMZERO_METADATA_JSON}"
    assert model["embodiment_tag"] == "oxe_droid"
    assert model["relative_action"] is True
    assert model["action_horizon"] == 24
    assert model["target_video_height"] == 176
    assert model["target_video_width"] == 320
    assert fsdp["strategy"] == "fsdp2"
    assert fsdp["gradient_checkpointing"] is True
    assert fsdp["cpu_offload"] is False
    assert fsdp["save_full_model_weights"] is True


def test_rlinf_bs1_gb32_config_uses_accumulated_effective_batch():
    cfg = yaml.safe_load(RLINF_BS1_GB32_CONFIG.read_text())

    assert cfg["cluster"]["component_placement"]["actor"] == "all"
    assert cfg["runner"]["task_type"] == "sft"
    assert cfg["runner"]["max_steps"] == 5000
    assert cfg["runner"]["save_interval"] == 5000
    assert cfg["data"]["train_data_paths"] == "${oc.env:DROID_DATA_ROOT}"
    assert cfg["data"]["sampling_mode"] == "multi_anchor"
    assert cfg["data"]["video_backend"] == "pyav"

    actor = cfg["actor"]
    fsdp = actor["fsdp_config"]
    assert actor["micro_batch_size"] == 1
    assert actor["global_batch_size"] == 32
    assert actor["training_backend"] == "fsdp"
    assert actor["model"]["model_type"] == "dreamzero"
    assert actor["model"]["is_lora"] is False
    assert actor["model"]["diffusion_model_pretrained_path"] == "${oc.env:WAN22_CKPT_DIR}"
    assert actor["model"]["metadata_json_path"] == "${oc.env:DREAMZERO_METADATA_JSON}"
    assert fsdp["strategy"] == "fsdp2"
    assert fsdp["gradient_checkpointing"] is True
    assert fsdp["cpu_offload"] is False
    assert fsdp["save_full_model_weights"] is True


def test_rlinf_160x320_bs4_gb64_20k_config_uses_wan22_resolution_and_save_interval():
    cfg = yaml.safe_load(RLINF_160X320_BS4_GB64_20K_CONFIG.read_text())

    assert cfg["cluster"]["component_placement"]["actor"] == "all"
    assert cfg["runner"]["task_type"] == "sft"
    assert cfg["runner"]["max_steps"] == 20000
    assert cfg["runner"]["save_interval"] == 1000
    assert cfg["data"]["train_data_paths"] == "${oc.env:DROID_DATA_ROOT}"
    assert cfg["data"]["num_workers"] == 8
    assert cfg["data"]["sampling_mode"] == "multi_anchor"
    assert cfg["data"]["video_backend"] == "pyav"

    actor = cfg["actor"]
    fsdp = actor["fsdp_config"]
    assert actor["micro_batch_size"] == 4
    assert actor["global_batch_size"] == 64
    assert actor["training_backend"] == "fsdp"
    assert actor["model"]["model_type"] == "dreamzero"
    assert actor["model"]["target_video_height"] == 160
    assert actor["model"]["target_video_width"] == 320
    assert actor["model"]["is_lora"] is False
    assert actor["model"]["relative_action"] is True
    assert actor["model"]["relative_action_per_horizon"] is False
    assert fsdp["strategy"] == "fsdp2"
    assert fsdp["gradient_checkpointing"] is True
    assert fsdp["cpu_offload"] is False
    assert fsdp["save_full_model_weights"] is True


def test_rlinf_libero_config_matches_upstream_training_shape():
    cfg = yaml.safe_load(RLINF_LIBERO_CONFIG.read_text())

    assert cfg["cluster"]["component_placement"]["actor"] == "all"
    assert cfg["runner"]["task_type"] == "sft"
    assert cfg["runner"]["max_steps"] == 50000
    assert cfg["runner"]["save_interval"] == 3000
    assert cfg["runner"]["log_interval"] == 100
    assert cfg["data"]["train_data_paths"] == "${oc.env:LIBERO_DATA_ROOT}"
    assert cfg["data"]["num_workers"] == 8
    assert cfg["data"]["prefetch_factor"] == 8
    assert cfg["data"]["sampling_mode"] == "multi_anchor"
    assert cfg["data"]["video_backend"] == "pyav"

    actor = cfg["actor"]
    model = actor["model"]
    fsdp = actor["fsdp_config"]
    assert actor["micro_batch_size"] == 32
    assert actor["global_batch_size"] == 256
    assert actor["training_backend"] == "fsdp"
    assert model["model_type"] == "dreamzero"
    assert model["precision"] == "fp32"
    assert model["diffusion_model_pretrained_path"] == "${oc.env:WAN22_CKPT_DIR}"
    assert model["metadata_json_path"] == "${oc.env:DREAMZERO_METADATA_JSON}"
    assert model["embodiment_tag"] == "libero_sim"
    assert model["action_horizon"] == 16
    assert model["num_action_per_block"] == 16
    assert model["target_video_height"] == 160
    assert model["target_video_width"] == 320
    assert model["target_view_height"] == 160
    assert model["target_view_width"] == 160
    assert model["is_lora"] is False
    assert model["relative_action"] is False
    assert model["relative_action_per_horizon"] is False
    assert fsdp["strategy"] == "fsdp2"
    assert fsdp["gradient_checkpointing"] is True
    assert fsdp["limit_all_gathers"] is False
    assert fsdp["forward_prefetch"] is True
    assert fsdp["backward_prefetch"] == "pre"
    assert fsdp["reshard_after_forward"] is False
    assert fsdp["save_full_model_weights"] is False


def test_rlinf_wrapper_runs_vendored_entry_and_generates_metadata():
    text = RLINF_WRAPPER.read_text()

    assert 'RLINF_ROOT=${RLINF_ROOT:-"$DREAMZERO_ROOT/third_party/RLinf"}' in text
    assert 'export PYTHONPATH="$RLINF_ROOT:$DREAMZERO_ROOT:${PYTHONPATH:-}"' in text
    assert "generate_dreamzero_metadata.py" in text
    assert "--preset oxe_droid" in text
    assert "train_vla_sft.py" in text
    assert "--config-path" in text
    assert "configs/rlinf" in text
    assert "RLINF_LOGGER_BACKENDS" in text
    assert "RLINF_CONFIG_NAME=$RLINF_CONFIG_NAME" in text
    assert 'runner.logger.project_name="$RLINF_WANDB_PROJECT"' in text
    assert 'runner.logger.logger_backends="$RLINF_LOGGER_BACKENDS"' in text
    assert 'actor.global_batch_size="$GLOBAL_BATCH_SIZE"' in text
    assert "RLINF_TARGET_VIDEO_HEIGHT" in text
    assert "actor.model.target_video_height" in text
    assert "actor.model.target_video_width" in text
    assert (
        'actor.fsdp_config.save_full_model_weights="$RLINF_SAVE_FULL_MODEL_WEIGHTS"'
        in text
    )
    assert "repair_dreamzero_metadata_video_resolutions" in text
    assert "Repaired DreamZero metadata video resolutions" in text


def test_rlinf_libero_wrapper_generates_libero_metadata_and_keeps_original_defaults():
    text = RLINF_LIBERO_WRAPPER.read_text()

    assert "LIBERO_DATA_ROOT" in text
    assert "DROID_DATA_ROOT" not in text
    assert "generate_dreamzero_metadata.py" in text
    assert "--preset libero_sim" in text
    assert "DreamZero Libero metadata OK" in text
    assert "RLINF_CONFIG_NAME=${RLINF_CONFIG_NAME:-libero_sft_dreamzero_5b}" in text
    assert "PER_DEVICE_BS=${PER_DEVICE_BS:-32}" in text
    assert "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-256}" in text
    assert "MAX_STEPS=${MAX_STEPS:-50000}" in text
    assert "SAVE_INTERVAL=${SAVE_INTERVAL:-3000}" in text
    assert "LOG_INTERVAL=${LOG_INTERVAL:-100}" in text
    assert "RLINF_SAVE_FULL_MODEL_WEIGHTS=${RLINF_SAVE_FULL_MODEL_WEIGHTS:-false}" in text
    assert "RLINF_TARGET_VIEW_HEIGHT" in text
    assert "RLINF_TARGET_VIEW_WIDTH" in text
    assert "data.train_data_paths=\"$LIBERO_DATA_ROOT\"" in text
    assert "actor.model.target_view_height" in text
    assert "actor.model.target_view_width" in text
    assert "actor.model.metadata_json_path=\"$DREAMZERO_METADATA_JSON\"" in text
    assert "repair_dreamzero_metadata_video_resolutions" not in text


def test_rlinf_libero_eval_wrapper_converts_dcp_and_records_two_video_streams():
    text = RLINF_LIBERO_EVAL_WRAPPER.read_text()

    assert "eval_embodied_agent.py" in text
    assert "libero_spatial_eval_dreamzero" in text
    assert "export MUJOCO_GL=${MUJOCO_GL:-osmesa}" in text
    assert "export PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-osmesa}" in text
    assert 'for module in ("robosuite", "bddl", "libero")' in text
    assert "importlib.util.find_spec(module)" in text
    assert "convert_dcp_to_pt.py" in text
    assert "--dcp_path \"$RLINF_DCP_PATH\"" in text
    assert "--output_path \"$RLINF_MODEL_PT\"" in text
    assert "runner.ckpt_path=\"$RLINF_MODEL_PT\"" in text
    assert "env.eval.total_num_envs=\"$EVAL_NUM_ENVS\"" in text
    assert "env.eval.specific_reset_id=\"$EVAL_SPECIFIC_RESET_ID\"" in text
    assert "env.eval.max_steps_per_rollout_epoch" in text
    assert "env.eval.video_cfg.video_base_dir=\"$EVAL_OUTPUT_ROOT/video/eval_env\"" in text
    assert "+actor.model.target_view_height=\"$RLINF_TARGET_VIEW_HEIGHT\"" in text
    assert "+actor.model.target_view_width=\"$RLINF_TARGET_VIEW_WIDTH\"" in text
    assert "RLINF_DREAMZERO_SAVE_PRED_VIDEO_DIR" in text
    assert "$EVAL_OUTPUT_ROOT/video/model_pred" in text
    assert "LIBERO environment package/import checks OK" in text
    assert "LIBERO_CLONE_IF_MISSING" in text
    assert "git -c http.version=HTTP/1.1 clone --depth 1 --filter=blob:none" in text
    assert "\"$LIBERO_GIT_URL\" \"$LIBERO_SOURCE_ROOT\"" in text
    assert "LIBERO_CLONE_RETRIES" in text
    assert "LIBERO_SOURCE_ROOT does not exist and LIBERO_CLONE_IF_MISSING=false" in text


def test_rlinf_dreamzero_policy_can_optionally_save_eval_predicted_video():
    text = RLINF_DREAMZERO_POLICY.read_text()

    assert "RLINF_DREAMZERO_SAVE_PRED_VIDEO_DIR" in text
    assert "RLINF_DREAMZERO_PRED_VIDEO_FPS" in text
    assert "RLINF_DREAMZERO_PRED_VIDEO_MAX_BATCH" in text
    assert "def _maybe_save_predicted_video" in text
    assert "action_head.vae.decode" in text
    assert "imageio.mimsave" in text
    assert 'mode != "eval"' in text
    assert 'model_pred.get("video_pred")' in text


def test_rlinf_libero_transform_separates_view_resize_from_model_video_target():
    text = RLINF_LIBERO_TRANSFORM.read_text()

    assert '"target_view_height"' in text
    assert '"target_view_width"' in text
    assert 'cfg.get("target_video_height", _DEFAULT_VIDEO_HEIGHT)' in text
    assert 'cfg.get("target_video_width", _DEFAULT_VIDEO_WIDTH)' in text


def test_rlinf_metadata_resolution_uses_width_height_order():
    text = RLINF_METADATA_TOOL.read_text()

    assert "height = int(shape[names.index(\"height\")])" in text
    assert "width = int(shape[names.index(\"width\")])" in text
    assert "return [width, height]" in text
    assert "return [height, width]" not in text


def test_rlinf_control_actors_do_not_reserve_cluster_cpus():
    cluster_text = RLINF_CLUSTER.read_text()
    node_text = RLINF_NODE.read_text()

    assert "num_cpus=0" in node_text
    assert "num_cpus=0" in cluster_text
    assert "cluster_num_nodes == 1" in node_text
    assert "ray.get_runtime_context().get_node_id()" in node_text
    assert "NodeAffinitySchedulingStrategy" in node_text
    assert "NodeAffinitySchedulingStrategy" in cluster_text


def test_rlinf_sft_worker_logs_gpu_memory_timeseries_metrics():
    text = RLINF_FSDP_SFT_WORKER.read_text()

    assert "torch.cuda.reset_peak_memory_stats(self.device)" in text
    assert "torch.cuda.max_memory_allocated(self.device)" in text
    assert "torch.cuda.max_memory_reserved(self.device)" in text
    assert '"peak_allocated_gib"' in text
    assert '"peak_reserved_gib"' in text
    assert '"step_time_s"' in text
    assert '"elapsed_time_s"' in text
    assert 'gpu_metrics[f"gpu_{metric_name}_max"]' in text
    assert 'gpu_metrics[f"gpu_rank_{rank}_{metric_name}"]' in text
    assert "training_step {self.global_step}: time=" in text


def test_dreamzero_action_loss_masks_support_micro_batch_gt_one():
    text = WAN_ACTION_HEAD.read_text()

    assert "has_real_action[:, None]" not in text
    assert "has_real_action_mask = has_real_action.float().reshape(" in text
    assert "action_loss_per_sample.ndim - 1" in text
    assert "has_real_action_mask * action_loss_per_sample" in text


def test_rlinf_cluster_job_points_to_baidu_and_vendored_rlinf():
    job = yaml.safe_load(RLINF_JOB.read_text())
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
    assert env["SAVE_INTERVAL"] == "5000"
    assert env["RLINF_SAVE_FULL_MODEL_WEIGHTS"] == "true"
    assert env["RLINF_VIDEO_BACKEND"] == "pyav"
    assert env["RLINF_LOGGER_BACKENDS"] == "[tensorboard,wandb]"
    assert env["RLINF_WANDB_PROJECT"] == "dreamzero"
    assert env["WANDB_MODE"] == "offline"
    assert (
        env["DREAMZERO_METADATA_JSON"]
        == "/data/nas_ray/home/robin_wang/dream-zero/metadata/droid_oxe_metadata.json"
    )
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert "third_party/RLinf" in cmd
    assert "pip install -e \"$RLINF_ROOT\" --no-deps" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "Vendored RLinf DreamZero pyav runtime imports OK" in cmd
    assert "bash scripts/train/rlinf_dreamzero_wan22_sft.sh" in cmd


def test_rlinf_bs1_gb32_job_points_to_baidu_and_full_droid():
    job = yaml.safe_load(RLINF_BS1_GB32_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 8
    assert task["name"] == "rlinf-dreamzero-wan22-5b-droid-bs1-gb32-5k"
    assert task["num_gpus"] == 8
    assert task["timeout"] == 172800
    assert env["NUM_GPUS"] == "8"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "32"
    assert env["MAX_STEPS"] == "5000"
    assert env["SAVE_INTERVAL"] == "5000"
    assert env["RLINF_CONFIG_NAME"] == "droid_sft_dreamzero_5b_bs1_gb32_5k"
    assert env["RLINF_SAVE_FULL_MODEL_WEIGHTS"] == "true"
    assert env["RLINF_VIDEO_BACKEND"] == "pyav"
    assert env["RLINF_LOGGER_BACKENDS"] == "[tensorboard,wandb]"
    assert env["RLINF_WANDB_PROJECT"] == "dreamzero"
    assert env["WANDB_MODE"] == "offline"
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_bs1_gb32_5k"
    )
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_bs1_gb32_5k"
    )
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert "Vendored RLinf DreamZero Wan2.2 5B DROID bs1 gb32 SFT preflight" in cmd
    assert "RLINF_CONFIG_NAME=$RLINF_CONFIG_NAME" in cmd
    assert "Vendored RLinf DreamZero pyav runtime imports OK" in cmd
    assert "third_party/RLinf" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "bash scripts/train/rlinf_dreamzero_wan22_sft.sh" in cmd


def test_rlinf_160x320_bs4_gb64_20k_job_points_to_baidu_and_saves_every_1k():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_20K_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 8
    assert task["name"] == "rlinf-dreamzero-wan22-5b-droid-160x320-bs4-gb64-20k"
    assert task["num_gpus"] == 8
    assert task["timeout"] == 345600
    assert env["NUM_GPUS"] == "8"
    assert env["PER_DEVICE_BS"] == "4"
    assert env["GLOBAL_BATCH_SIZE"] == "64"
    assert env["MAX_STEPS"] == "20000"
    assert env["SAVE_INTERVAL"] == "1000"
    assert env["RLINF_CONFIG_NAME"] == "droid_sft_dreamzero_5b_160x320_bs4_gb64_20k"
    assert env["RLINF_DATALOADER_NUM_WORKERS"] == "8"
    assert env["RLINF_TARGET_VIDEO_HEIGHT"] == "160"
    assert env["RLINF_TARGET_VIDEO_WIDTH"] == "320"
    assert env["RLINF_SAVE_FULL_MODEL_WEIGHTS"] == "true"
    assert env["RLINF_VIDEO_BACKEND"] == "pyav"
    assert env["RLINF_LOGGER_BACKENDS"] == "[tensorboard,wandb]"
    assert env["RLINF_WANDB_PROJECT"] == "dreamzero"
    assert env["WANDB_MODE"] == "offline"
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert "Vendored RLinf DreamZero Wan2.2 5B DROID 160x320 bs4 gb64 20k SFT preflight" in cmd
    assert "RLINF_TARGET_VIDEO_HEIGHT=$RLINF_TARGET_VIDEO_HEIGHT" in cmd
    assert "RLINF_TARGET_VIDEO_WIDTH=$RLINF_TARGET_VIDEO_WIDTH" in cmd
    assert "third_party/RLinf" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "bash scripts/train/rlinf_dreamzero_wan22_sft.sh" in cmd


def test_rlinf_libero_job_points_to_baidu_and_keeps_upstream_training_params():
    job = yaml.safe_load(RLINF_LIBERO_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 8
    assert task["name"] == "rlinf-dreamzero-wan22-5b-libero-original-50k"
    assert task["num_gpus"] == 8
    assert task["timeout"] == 604800
    assert env["NUM_GPUS"] == "8"
    assert env["PER_DEVICE_BS"] == "32"
    assert env["GLOBAL_BATCH_SIZE"] == "256"
    assert env["MAX_STEPS"] == "50000"
    assert env["SAVE_INTERVAL"] == "3000"
    assert env["LOG_INTERVAL"] == "100"
    assert env["RLINF_CONFIG_NAME"] == "libero_sft_dreamzero_5b"
    assert env["RLINF_DATALOADER_NUM_WORKERS"] == "8"
    assert env["RLINF_PREFETCH_FACTOR"] == "8"
    assert env["RLINF_SAVE_FULL_MODEL_WEIGHTS"] == "false"
    assert env["RLINF_TARGET_VIDEO_HEIGHT"] == "160"
    assert env["RLINF_TARGET_VIDEO_WIDTH"] == "320"
    assert env["RLINF_TARGET_VIEW_HEIGHT"] == "160"
    assert env["RLINF_TARGET_VIEW_WIDTH"] == "160"
    assert env["RLINF_VIDEO_BACKEND"] == "pyav"
    assert env["RLINF_LOGGER_BACKENDS"] == "[tensorboard,wandb]"
    assert env["RLINF_WANDB_PROJECT"] == "dreamzero"
    assert env["WANDB_MODE"] == "offline"
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_libero_original_50k"
    )
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_libero_original_50k"
    )
    assert (
        env["LIBERO_DATA_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/data/libero"
    )
    assert (
        env["DREAMZERO_METADATA_JSON"]
        == "/data/nas_ray/home/robin_wang/dream-zero/metadata/libero_sim_metadata.json"
    )
    assert "Vendored RLinf DreamZero Wan2.2 5B Libero original-parameter SFT preflight" in cmd
    assert "libero_sft_dreamzero_5b.yaml" in cmd
    assert "data_transforms/libero_sim.py" in cmd
    assert "Vendored RLinf DreamZero Libero runtime imports OK" in cmd
    assert "third_party/RLinf" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "bash scripts/train/rlinf_dreamzero_wan22_libero_sft.sh" in cmd


def test_rlinf_libero_step9000_eval_job_uses_one_episode_and_video_outputs():
    job = yaml.safe_load(RLINF_LIBERO_STEP9000_EVAL_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-libero-step9000-one-episode-eval"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 28800
    assert env["RLINF_STEP"] == "9000"
    assert env["RLINF_DCP_PATH"].endswith(
        "checkpoints/global_step_9000/actor/dcp_checkpoint"
    )
    assert env["RLINF_MODEL_PT"].endswith(
        "checkpoints/global_step_9000/actor/model_state_dict/model.pt"
    )
    assert env["EVAL_EXPERIMENT_NAME"] == (
        "rlinf_wan22_5b_libero_step9000_one_episode"
    )
    assert env["EVAL_OUTPUT_ROOT"].endswith(
        "eval_outputs/rlinf_wan22_5b_libero_step9000_one_episode"
    )
    assert env["EVAL_NUM_ENVS"] == "1"
    assert env["EVAL_ROLLOUT_EPOCH"] == "1"
    assert env["EVAL_SPECIFIC_RESET_ID"] == "0"
    assert env["EVAL_MAX_EPISODE_STEPS"] == "240"
    assert env["EVAL_MAX_STEPS_PER_ROLLOUT_EPOCH"] == "240"
    assert env["RLINF_LOGGER_BACKENDS"] == "[tensorboard]"
    assert env["RLINF_TARGET_VIDEO_HEIGHT"] == "160"
    assert env["RLINF_TARGET_VIDEO_WIDTH"] == "320"
    assert env["RLINF_TARGET_VIEW_HEIGHT"] == "160"
    assert env["RLINF_TARGET_VIEW_WIDTH"] == "160"
    assert (
        env["DREAMZERO_METADATA_JSON"]
        == "/data/nas_ray/home/robin_wang/dream-zero/metadata/libero_sim_metadata.json"
    )
    assert env["MUJOCO_GL"] == "osmesa"
    assert env["PYOPENGL_PLATFORM"] == "osmesa"
    assert env["WANDB_MODE"] == "offline"
    assert (
        env["LIBERO_SOURCE_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/LIBERO"
    )
    assert env["LIBERO_GIT_URL"] == "https://github.com/RLinf/LIBERO.git"
    assert env["LIBERO_CLONE_IF_MISSING"] == "false"
    assert "libero_spatial_eval_dreamzero.yaml" in cmd
    assert "ensure_osmesa_runtime" in cmd
    assert "ctypes.util.find_library" in cmd
    assert "OSMesa" in cmd
    assert "apt-get install -y --no-install-recommends" in cmd
    assert "libosmesa6" in cmd
    assert "libosmesa6-dev" in cmd
    assert "requirements/embodied/envs/common.txt" in cmd
    assert "git --version" in cmd
    assert "RLinf DreamZero Libero eval base imports OK" in cmd
    assert "bash scripts/eval/rlinf_dreamzero_wan22_libero_eval.sh" in cmd


def test_rlinf_full100_compare_job_matches_local_fsdp_100step_shape():
    job = yaml.safe_load(RLINF_COMPARE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 4
    assert task["name"] == "rlinf-dreamzero-wan22-5b-droid-full100-compare"
    assert task["num_gpus"] == 4
    assert task["timeout"] == 14400
    assert env["NUM_GPUS"] == "4"
    assert env["PER_DEVICE_BS"] == "1"
    assert env["GLOBAL_BATCH_SIZE"] == "4"
    assert env["MAX_STEPS"] == "100"
    assert env["SAVE_INTERVAL"] == "-1"
    assert env["LOG_INTERVAL"] == "10"
    assert env["RLINF_SAVE_FULL_MODEL_WEIGHTS"] == "false"
    assert env["RLINF_VIDEO_BACKEND"] == "pyav"
    assert env["RLINF_LOGGER_BACKENDS"] == "[tensorboard,wandb]"
    assert env["RLINF_WANDB_PROJECT"] == "dreamzero"
    assert env["WANDB_MODE"] == "offline"
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_full100_compare"
    )
    assert (
        env["OUTPUT_DIR"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_full100_compare"
    )
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert "Vendored RLinf DreamZero Wan2.2 5B DROID full100 compare" in cmd
    assert "Vendored RLinf DreamZero pyav runtime imports OK" in cmd
    assert "third_party/RLinf" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "bash scripts/train/rlinf_dreamzero_wan22_sft.sh" in cmd


def test_rlinf_runtime_requirements_include_rlinf_dreamzero_requirements():
    requirements = RLINF_REQUIREMENTS.read_text()

    assert "diffusers==0.37.1" in requirements
    assert "huggingface_hub==0.34.2" in requirements
    assert "peft==0.17.0" in requirements
    assert "lerobot==0.3.3" in requirements
    assert "torchcodec>=0.2.1,<0.6.0" in requirements
    assert "torchdata" in requirements
    assert "sortedcontainers" in requirements


def test_rlinf_wan22_sim_eval_wrapper_runs_full_sim_eval():
    text = RLINF_SIM_EVAL_WRAPPER.read_text()

    assert "serve_dreamzero_wan22.py" in text
    assert "run_sim_eval.py" in text
    assert "_ensure_eval_conf" in text
    assert "model/dreamzero/action_head=wan_flow_matching_action_tf_wan22" in text
    assert "data=dreamzero/droid_relative_wan22" in text
    assert "action_horizon=24" in text
    assert "num_frames=33" in text
    assert "experiment_cfg/metadata.json" in text


def test_rlinf_wan22_smoke_wrapper_uses_debug_video_and_eval_conf():
    text = RLINF_SMOKE_WRAPPER.read_text()

    assert "cluster_sim_eval_wan22" in text
    assert "_ensure_eval_conf" in text
    assert "_resolve_model_path" in text
    serve_text = Path(DREAMZERO_ROOT / "eval_utils/serve_dreamzero_wan22.py").read_text()
    assert "_force_eval_video_resolution" in serve_text
    assert "transform.height = int(target_h)" in serve_text
    assert "transform.width = int(target_w)" in serve_text
    assert "transform.eval_transform = get_transform(mode=\"eval\")" in serve_text
    assert "--image_height" in text
    assert "--image_width" in text
    assert "debug_image/exterior_image_1_left.mp4" in text
    assert "debug_image/exterior_image_2_left.mp4" in text
    assert "debug_image/wrist_image_left.mp4" in text
    assert "test_client_AR.py" in text


def test_rlinf_wan22_5k_sim_eval_job_converts_and_evaluates_checkpoint():
    job = yaml.safe_load(RLINF_SIM_EVAL_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == "rlinf-dreamzero-wan22-5b-bs1-gb32-5k-sim-eval"
    assert task["num_gpus"] == 1
    assert task["timeout"] == 28800
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_bs1_gb32_5k"
    )
    assert env["RLINF_EXPERIMENT_NAME"] == "rlinf_dreamzero_wan22_5b_droid_bs1_gb32_5k"
    assert env["RLINF_STEP"] == "5000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_5000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["TOKENIZER_DIR"] == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/umt5-xxl"
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["SIM_EVALS_ROOT"] == "/data/nas_ray/home/robin_wang/dream-zero/sim-evals"
    assert env["EVAL_SCENES"] == "1,2,3"
    assert env["EVAL_EPISODES"] == "10"
    assert env["PORT"] == "5001"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "python eval_utils/cluster_sim_eval_wan22.py" in cmd


def test_rlinf_wan22_5k_smoke_job_converts_and_runs_debug_video_smoke():
    job = yaml.safe_load(RLINF_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == "rlinf-dreamzero-wan22-5b-bs1-gb32-5k-smoke"
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_bs1_gb32_5k"
    )
    assert env["RLINF_EXPERIMENT_NAME"] == "rlinf_dreamzero_wan22_5b_droid_bs1_gb32_5k"
    assert env["RLINF_STEP"] == "5000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_5000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_5000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith("rlinf_wan22_5b_smoke_gen")
    assert env["PORT"] == "5002"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_160x320_bs4_gb64_step1000_smoke_job_is_strict():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP1000_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-bs4-gb64-step1000-smoke"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["RLINF_STEP"] == "1000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_1000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_1000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step1000_smoke_gen"
    )
    assert env["PORT"] == "5004"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "global_step checkpoint" not in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_160x320_bs4_gb64_step2000_smoke_job_is_strict():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP2000_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-bs4-gb64-step2000-smoke"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["RLINF_STEP"] == "2000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_2000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step2000_smoke_gen"
    )
    assert env["PORT"] == "5003"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "global_step checkpoint" not in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_160x320_bs4_gb64_step3000_smoke_job_is_strict():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP3000_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-bs4-gb64-step3000-smoke"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["RLINF_STEP"] == "3000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_3000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_3000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step3000_smoke_gen"
    )
    assert env["PORT"] == "5005"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "global_step checkpoint" not in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_160x320_bs4_gb64_step15000_smoke_job_is_strict():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP15000_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-bs4-gb64-step15000-smoke"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["RLINF_STEP"] == "15000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_15000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_15000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step15000_smoke_gen"
    )
    assert env["PORT"] == "5006"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "global_step checkpoint" not in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_160x320_bs4_gb64_step18000_smoke_job_is_strict():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP18000_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-bs4-gb64-step18000-smoke"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["RLINF_STEP"] == "18000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_18000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_18000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step18000_smoke_gen"
    )
    assert env["PORT"] == "5007"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "global_step checkpoint" not in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_160x320_bs4_gb64_step20000_smoke_job_is_strict():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP20000_SMOKE_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-bs4-gb64-step20000-smoke"
    )
    assert task["num_gpus"] == 1
    assert task["timeout"] == 14400
    assert (
        env["RLINF_OUTPUT_ROOT"]
        == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/"
        "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert (
        env["RLINF_EXPERIMENT_NAME"]
        == "rlinf_dreamzero_wan22_5b_droid_160x320_bs4_gb64_20k"
    )
    assert env["RLINF_STEP"] == "20000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_20000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_20000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step20000_smoke_gen"
    )
    assert env["PORT"] == "5008"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert env["FORCE_WAN22_EVAL_CONF"] == "1"
    assert "debug_image/exterior_image_1_left.mp4" in cmd
    assert "requirements-rlinf-dreamzero-runtime.txt" in cmd
    assert "fsdp_dreamzero_convertor" in cmd
    assert "convertor.ckpt_path=\"$RLINF_FULL_WEIGHTS\"" in cmd
    assert "convertor.save_path=\"$RLINF_HF_MODEL_PATH\"" in cmd
    assert "global_step checkpoint" not in cmd
    assert "python eval_utils/cluster_smoke_wan22.py" in cmd


def test_rlinf_wan22_step20000_droid_open_loop_job_uses_dataset_video():
    job = yaml.safe_load(RLINF_160X320_BS4_GB64_STEP20000_DROID_OPEN_LOOP_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]
    wrapper_text = RLINF_DROID_OPEN_LOOP_WRAPPER.read_text()
    client_text = RLINF_DROID_OPEN_LOOP_CLIENT.read_text()

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 1
    assert task["name"] == (
        "rlinf-dreamzero-wan22-5b-160x320-step20000-droid-open-loop"
    )
    assert task["num_gpus"] == 1
    assert env["RLINF_STEP"] == "20000"
    assert env["RLINF_FULL_WEIGHTS"].endswith(
        "checkpoints/global_step_20000/actor/model_state_dict/full_weights.pt"
    )
    assert env["RLINF_HF_MODEL_PATH"].endswith("hf_model/global_step_20000_actor")
    assert env["MODEL_PATH"] == env["RLINF_HF_MODEL_PATH"]
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith(
        "rlinf_wan22_5b_160x320_bs4_gb64_step20000_droid_indomain_gen"
    )
    assert env["PORT"] == "5010"
    assert env["NUM_EPISODES"] == "2"
    assert env["NUM_CHUNKS"] == "1"
    assert env["IMAGE_HEIGHT"] == "160"
    assert env["IMAGE_WIDTH"] == "320"
    assert "debug_image/" not in cmd
    assert "DROID_DATA_ROOT/meta/info.json" in cmd
    assert "python eval_utils/cluster_droid_open_loop_wan22.py" in cmd
    assert "eval_utils/droid_open_loop_client.py" in wrapper_text
    assert "droid_gt_composites" in client_text
    assert "CLIENT_CAMERA_TO_DROID_VIDEO_KEY" in client_text
    assert "--send-image-height" in client_text


def test_dreamzero_14b_droid_open_loop_job_uses_released_checkpoint_and_dataset_video():
    job = yaml.safe_load(DREAMZERO_14B_DROID_OPEN_LOOP_JOB.read_text())
    env = job["os_env_vars"]
    task = job["tasks"][0]
    cmd = task["cmd"]
    wrapper_text = DREAMZERO_14B_DROID_OPEN_LOOP_WRAPPER.read_text()
    server_text = DREAMZERO_14B_SERVER.read_text()

    assert job["cluster"] == "baidu_a800"
    assert job["num_gpus"] == 2
    assert task["name"] == "dreamzero-14b-droid-open-loop"
    assert task["num_gpus"] == 2
    assert env["MODEL_PATH"] == "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/DreamZero-DROID"
    assert env["DROID_DATA_ROOT"] == "/data/nas_ray/project/rx/dataset/droid_lerobot"
    assert env["OUT_DIR"].endswith("dreamzero_14b_droid_indomain_gen")
    assert env["NUM_GPUS"] == "2"
    assert env["PORT"] == "5011"
    assert env["NUM_EPISODES"] == "2"
    assert env["NUM_CHUNKS"] == "1"
    assert env["SEND_IMAGE_HEIGHT"] == "180"
    assert env["SEND_IMAGE_WIDTH"] == "320"
    assert env["GT_IMAGE_HEIGHT"] == "352"
    assert env["GT_IMAGE_WIDTH"] == "640"
    assert "debug_image/" not in cmd
    assert "DROID_DATA_ROOT/meta/info.json" in cmd
    assert "python eval_utils/cluster_droid_open_loop_14b.py" in cmd
    assert "socket_test_optimized_AR.py" in wrapper_text
    assert "--output-dir" in wrapper_text
    assert "eval_utils/droid_open_loop_client.py" in wrapper_text
    assert "output_dir: str | None = None" in server_text
