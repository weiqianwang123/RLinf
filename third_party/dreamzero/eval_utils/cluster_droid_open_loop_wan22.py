"""Cluster wrapper for tiny in-domain DROID open-loop DreamZero checks."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

from eval_utils.cluster_sim_eval_wan22 import (
    _ensure_eval_conf,
    _has_safetensors_weights,
    _require_file,
    _require_nonempty_dir,
    _resolve_model_path,
)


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

    droid_root = Path(
        os.environ.get("DROID_DATA_ROOT", "/data/nas_ray/project/rx/dataset/droid_lerobot")
    )
    _require_nonempty_dir(droid_root, "DROID_DATA_ROOT")
    _require_file(droid_root / "meta/info.json", "DROID LeRobot info.json")
    _require_file(droid_root / "meta/episodes.jsonl", "DROID LeRobot episodes.jsonl")

    out_dir = Path(
        os.environ.get(
            "OUT_DIR",
            "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_droid_open_loop",
        )
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    port = int(os.environ.get("PORT", "8000"))
    timeout = float(os.environ.get("SERVER_START_TIMEOUT", "3600"))
    image_height = os.environ.get("IMAGE_HEIGHT", "160")
    image_width = os.environ.get("IMAGE_WIDTH", "320")
    num_chunks = os.environ.get("NUM_CHUNKS", "1")
    num_episodes = os.environ.get("NUM_EPISODES", "1")
    start_frame = os.environ.get("DROID_START_FRAME", "0")
    episodes = os.environ.get("DROID_EPISODES", "")
    prompt = os.environ.get("DROID_PROMPT", "")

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
        "--save_video_pred",
        "--video_output_dir",
        str(out_dir / "generated"),
    ]
    if tokenizer_dir:
        server_cmd.extend(["--tokenizer_path", tokenizer_dir])

    client_cmd = [
        sys.executable,
        "eval_utils/droid_open_loop_client.py",
        "--dataset-root",
        str(droid_root),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--output-dir",
        str(out_dir),
        "--num-episodes",
        num_episodes,
        "--start-frame",
        start_frame,
        "--num-chunks",
        num_chunks,
        "--image-height",
        image_height,
        "--image-width",
        image_width,
    ]
    if episodes:
        client_cmd.extend(["--episodes", episodes])
    if prompt:
        client_cmd.extend(["--prompt", prompt])

    print("Starting DreamZero Wan2.2 5B server:", " ".join(server_cmd), flush=True)
    server = subprocess.Popen(server_cmd, start_new_session=True)
    try:
        _wait_for_port("127.0.0.1", port, timeout, server)
        print("Server ready; running DROID open-loop client:", " ".join(client_cmd), flush=True)
        subprocess.run(client_cmd, check=True)
        print(f"DROID open-loop outputs saved under {out_dir}", flush=True)
    finally:
        _terminate(server)


if __name__ == "__main__":
    main()
