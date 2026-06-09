"""Cluster simulation evaluation wrapper for the released DreamZero-DROID 14B checkpoint.

This is the full simulation-eval companion to ``cluster_smoke_14b.py``. It starts
the distributed DreamZero websocket policy server, waits until the port is
reachable, then runs ``run_sim_eval.py`` against one or more DROID sim scenes.

Required environment variables:
  MODEL_PATH: DreamZero-DROID 14B checkpoint directory.
  SIM_EVALS_ROOT: local checkout of https://github.com/arhanjain/sim-evals.git.

Optional environment variables:
  NUM_GPUS: number of server GPUs/ranks, default 2.
  PORT: websocket server port, default 5000.
  SERVER_START_TIMEOUT: seconds to wait for server readiness, default 3600.
  EVAL_SCENES: comma-separated scene ids, default "1,2,3".
  EVAL_EPISODES: episodes per scene, default 10.
  EVAL_OUTPUT_ROOT: directory for videos and summaries.
  OPEN_LOOP_HORIZON: actions to execute before requesting a new chunk, default 8.
  INDEX: output directory index passed to socket_test_optimized_AR.py, default 0.
  MAX_CHUNK_SIZE: optional max_chunk_size override for inference.
  ENABLE_DIT_CACHE: set to 0/false/no to disable --enable-dit-cache.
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


def _env_truthy(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def _parse_scenes(value: str) -> list[int]:
    scenes = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        scenes.append(int(item))
    if not scenes:
        raise RuntimeError("EVAL_SCENES must contain at least one scene id")
    return scenes


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)

    model_path_str = os.environ.get("MODEL_PATH")
    if not model_path_str:
        raise RuntimeError("MODEL_PATH must point to a DreamZero-DROID 14B checkpoint")
    model_path = Path(model_path_str)
    _require_dir(model_path, "MODEL_PATH")
    _require_file(model_path / "config.json", "DreamZero-DROID config")
    _require_file(model_path / "experiment_cfg/conf.yaml", "DreamZero-DROID experiment config")
    if not (model_path / "model.safetensors").is_file() and not (
        model_path / "model.safetensors.index.json"
    ).is_file():
        raise RuntimeError(f"missing DreamZero-DROID safetensors weights under {model_path}")

    sim_evals_root = Path(
        os.environ.get(
            "SIM_EVALS_ROOT",
            "/data/nas_ray/home/robin_wang/dream-zero/sim-evals",
        )
    )
    sim_assets_dir = Path(os.environ.get("SIM_EVALS_ASSETS_DIR", str(sim_evals_root / "assets")))
    _require_dir(sim_evals_root, "SIM_EVALS_ROOT")
    _require_nonempty_dir(sim_assets_dir, "SIM_EVALS_ASSETS_DIR")

    num_gpus = int(os.environ.get("NUM_GPUS", "2"))
    port = int(os.environ.get("PORT", "5000"))
    timeout = float(os.environ.get("SERVER_START_TIMEOUT", "3600"))
    index = os.environ.get("INDEX", "0")
    max_chunk_size = os.environ.get("MAX_CHUNK_SIZE", "")
    scenes = _parse_scenes(os.environ.get("EVAL_SCENES", "1,2,3"))
    episodes = os.environ.get("EVAL_EPISODES", "10")
    open_loop_horizon = os.environ.get("OPEN_LOOP_HORIZON", "8")
    output_root = Path(
        os.environ.get(
            "EVAL_OUTPUT_ROOT",
            "/data/nas_ray/home/robin_wang/dream-zero/eval_outputs/dreamzero_14b_sim",
        )
    )
    output_root.mkdir(parents=True, exist_ok=True)

    server_cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={num_gpus}",
        "socket_test_optimized_AR.py",
        "--port",
        str(port),
        "--model-path",
        str(model_path),
        "--index",
        index,
    ]
    if _env_truthy("ENABLE_DIT_CACHE", True):
        server_cmd.append("--enable-dit-cache")
    if max_chunk_size:
        server_cmd.extend(["--max-chunk-size", max_chunk_size])

    env = os.environ.copy()
    pythonpath_parts = [
        str(sim_evals_root),
        str(repo_root / "eval_utils"),
        str(repo_root),
    ]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)

    print("Starting DreamZero-DROID 14B server:", " ".join(server_cmd), flush=True)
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
            print("Running DreamZero-DROID sim eval:", " ".join(eval_cmd), flush=True)
            subprocess.run(eval_cmd, cwd=sim_evals_root, env=env, check=True)

        print("DreamZero-DROID 14B simulation evaluation completed", flush=True)
        print(f"Outputs saved under: {output_root}", flush=True)
    finally:
        _terminate(server)


if __name__ == "__main__":
    main()
