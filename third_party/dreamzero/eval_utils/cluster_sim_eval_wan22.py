"""Cluster simulation evaluation wrapper for DreamZero Wan2.2 5B checkpoints.

This is the full simulation-eval companion to ``cluster_smoke_wan22.py``. It
starts the Wan2.2 websocket policy server, waits until the port is reachable,
then runs ``run_sim_eval.py`` against one or more DROID sim scenes.

The input MODEL_PATH can point directly at a HuggingFace/DreamZero checkpoint or
at a parent directory containing one. RLinf-converted checkpoints may not carry
``experiment_cfg/conf.yaml``; when it is missing, this wrapper writes a minimal
resolved eval config using the repository's Wan2.2 DROID config and the
checkpoint's ``experiment_cfg/metadata.json``.
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def _wait_for_port(
    host: str,
    port: int,
    timeout: float,
    proc: subprocess.Popen | None = None,
) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited before opening {host}:{port}")
        try:
            with socket.create_connection((host, port), timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise TimeoutError(f"server did not open {host}:{port} within {timeout:.0f}s")


def _terminate(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait(timeout=30)


def _require_dir(path: Path, label: str) -> None:
    if not path.is_dir():
        raise RuntimeError(f"{label} does not exist or is not a directory: {path}")


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"{label} does not exist or is not a file: {path}")


def _require_nonempty_dir(path: Path, label: str) -> None:
    _require_dir(path, label)
    if not any(path.iterdir()):
        raise RuntimeError(f"{label} is empty: {path}")


def _has_safetensors_weights(path: Path) -> bool:
    return (
        (path / "model.safetensors").is_file()
        or (path / "model.safetensors.index.json").is_file()
        or any(path.glob("model-*.safetensors"))
    )


def _is_hf_model_dir(path: Path) -> bool:
    return (path / "config.json").is_file() and _has_safetensors_weights(path)


def _resolve_model_path(path: Path) -> Path:
    if _is_hf_model_dir(path):
        return path

    candidates = []
    for config_path in path.rglob("config.json"):
        candidate = config_path.parent
        if _is_hf_model_dir(candidate):
            candidates.append(candidate)

    if not candidates:
        raise RuntimeError(
            "MODEL_PATH does not contain a DreamZero HF checkpoint. Expected "
            f"config.json plus safetensors weights under {path}"
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _env_truthy(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _parse_scenes(value: str) -> list[int]:
    scenes = []
    for item in value.split(","):
        item = item.strip()
        if item:
            scenes.append(int(item))
    if not scenes:
        raise RuntimeError("EVAL_SCENES must contain at least one scene id")
    return scenes


def _ensure_eval_conf(model_path: Path, repo_root: Path, tokenizer_dir: str | None) -> None:
    exp_cfg_dir = model_path / "experiment_cfg"
    conf_path = exp_cfg_dir / "conf.yaml"
    metadata_path = exp_cfg_dir / "metadata.json"
    _require_file(metadata_path, "DreamZero eval metadata")
    if conf_path.is_file() and not _env_truthy("FORCE_WAN22_EVAL_CONF", True):
        return

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from omegaconf import OmegaConf

    configs_dir = repo_root / "groot/vla/configs"
    _require_dir(configs_dir, "DreamZero Hydra configs")

    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    droid_data_root = os.environ.get(
        "DROID_DATA_ROOT",
        "/data/nas_ray/project/rx/dataset/droid_lerobot",
    )
    tokenizer_path = tokenizer_dir or os.environ.get("TOKENIZER_DIR", "google/umt5-xxl")
    overrides = [
        "data=dreamzero/droid_relative_wan22",
        "model/dreamzero/action_head=wan_flow_matching_action_tf_wan22",
        f"tokenizer_path={tokenizer_path}",
        f"droid_data_root={droid_data_root}",
        f"output_dir={model_path}",
        "wandb_project=dreamzero_eval",
        "ray_num_workers=1",
        "global_batch_size=1",
        "per_device_train_batch_size=1",
        "action_horizon=24",
        "num_action_per_block=24",
        "num_frame_per_block=2",
        "num_frames=33",
        "train_architecture=full",
        "save_lora_only=false",
        "eval_bf16=true",
    ]

    with initialize_config_dir(config_dir=str(configs_dir), version_base="1.1"):
        cfg = compose(config_name="conf", overrides=overrides)

    exp_cfg_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, conf_path, resolve=False)
    print(f"Wrote generated DreamZero Wan2.2 eval config: {conf_path}", flush=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)

    model_path_str = os.environ.get("MODEL_PATH")
    if not model_path_str:
        raise RuntimeError("MODEL_PATH must point to a DreamZero Wan2.2 5B checkpoint")
    model_path = _resolve_model_path(Path(model_path_str))
    _require_file(model_path / "config.json", "DreamZero Wan2.2 config")
    if not _has_safetensors_weights(model_path):
        raise RuntimeError(f"missing DreamZero Wan2.2 safetensors weights under {model_path}")

    tokenizer_dir = os.environ.get("TOKENIZER_DIR", "")
    if tokenizer_dir:
        _require_nonempty_dir(Path(tokenizer_dir), "TOKENIZER_DIR")
    _ensure_eval_conf(model_path, repo_root, tokenizer_dir or None)
    _require_file(model_path / "experiment_cfg/conf.yaml", "DreamZero eval config")

    sim_evals_root = Path(
        os.environ.get(
            "SIM_EVALS_ROOT",
            "/data/nas_ray/home/robin_wang/dream-zero/sim-evals",
        )
    )
    sim_assets_dir = Path(os.environ.get("SIM_EVALS_ASSETS_DIR", str(sim_evals_root / "assets")))
    _require_dir(sim_evals_root, "SIM_EVALS_ROOT")
    _require_nonempty_dir(sim_assets_dir, "SIM_EVALS_ASSETS_DIR")

    port = int(os.environ.get("PORT", "5001"))
    timeout = float(os.environ.get("SERVER_START_TIMEOUT", "3600"))
    image_height = os.environ.get("IMAGE_HEIGHT", "160")
    image_width = os.environ.get("IMAGE_WIDTH", "320")
    scenes = _parse_scenes(os.environ.get("EVAL_SCENES", "1,2,3"))
    episodes = os.environ.get("EVAL_EPISODES", "10")
    open_loop_horizon = os.environ.get("OPEN_LOOP_HORIZON", "8")
    output_root = Path(
        os.environ.get(
            "EVAL_OUTPUT_ROOT",
            "/data/nas_ray/home/robin_wang/dream-zero/eval_outputs/dreamzero_wan22_sim",
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)
    video_pred_dir = output_root / "video_pred"
    video_pred_dir.mkdir(parents=True, exist_ok=True)

    server_cmd = [
        sys.executable,
        "eval_utils/serve_dreamzero_wan22.py",
        "--model_path",
        str(model_path),
        "--port",
        str(port),
        "--host",
        "0.0.0.0",
        "--image_height",
        image_height,
        "--image_width",
        image_width,
    ]
    if _env_truthy("SAVE_VIDEO_PRED", True):
        server_cmd.extend(["--save_video_pred", "--video_output_dir", str(video_pred_dir)])
    if tokenizer_dir:
        server_cmd.extend(["--tokenizer_path", tokenizer_dir])

    env = os.environ.copy()
    pythonpath_parts = [
        str(sim_evals_root),
        str(repo_root / "eval_utils"),
        str(repo_root),
    ]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)

    print("Starting DreamZero Wan2.2 5B server:", " ".join(server_cmd), flush=True)
    server = subprocess.Popen(server_cmd, cwd=repo_root, env=env, start_new_session=True)
    try:
        _wait_for_port("127.0.0.1", port, timeout, server)
        print(f"Server is ready on port {port}; running sim eval scenes={scenes}", flush=True)

        for scene in scenes:
            scene_output_dir = output_root / f"scene_{scene}"
            scene_output_dir.mkdir(parents=True, exist_ok=True)
            eval_cmd = [
                sys.executable,
                str(repo_root / "eval_utils/run_sim_eval.py"),
                "--episodes",
                episodes,
                "--scene",
                str(scene),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--open-loop-horizon",
                open_loop_horizon,
                "--output-dir",
                str(scene_output_dir),
            ]
            print("Running DreamZero Wan2.2 sim eval:", " ".join(eval_cmd), flush=True)
            subprocess.run(eval_cmd, cwd=sim_evals_root, env=env, check=True)

        print("DreamZero Wan2.2 5B simulation evaluation completed", flush=True)
        print(f"Resolved MODEL_PATH: {model_path}", flush=True)
        print(f"Outputs saved under: {output_root}", flush=True)
    finally:
        _terminate(server)


if __name__ == "__main__":
    main()
