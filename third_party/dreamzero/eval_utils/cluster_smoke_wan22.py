"""Cluster smoke test for DreamZero Wan2.2 5B evaluation.

This wrapper is intended for an md_ai_kit Git workspace job. It starts the
Wan2.2 5B policy server, waits until the websocket port is reachable, runs the
repository's lightweight debug-video client, and then shuts the server down.

Required environment variables:
  MODEL_PATH: DreamZero Wan2.2 5B checkpoint directory.

Optional environment variables:
  TOKENIZER_DIR: tokenizer directory override.
  OUT_DIR: directory for saved predicted videos.
  PORT: websocket server port, default 8000.
  NUM_CHUNKS: number of debug chunks sent after the first frame, default 1.
  SERVER_START_TIMEOUT: seconds to wait for the server port, default 1800.
"""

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


DEBUG_VIDEOS = (
    "debug_image/exterior_image_1_left.mp4",
    "debug_image/exterior_image_2_left.mp4",
    "debug_image/wrist_image_left.mp4",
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

    model_path = os.environ.get("MODEL_PATH")
    if not model_path:
        raise RuntimeError("MODEL_PATH must point to a DreamZero Wan2.2 5B checkpoint")
    resolved_model_path = _resolve_model_path(Path(model_path))
    _require_file(resolved_model_path / "config.json", "DreamZero Wan2.2 config")
    if not _has_safetensors_weights(resolved_model_path):
        raise RuntimeError(f"missing DreamZero Wan2.2 safetensors weights under {resolved_model_path}")

    tokenizer_dir = os.environ.get("TOKENIZER_DIR", "")
    if tokenizer_dir:
        _require_nonempty_dir(Path(tokenizer_dir), "TOKENIZER_DIR")
    _ensure_eval_conf(resolved_model_path, repo_root, tokenizer_dir or None)
    _require_file(resolved_model_path / "experiment_cfg/conf.yaml", "DreamZero eval config")
    for rel_path in DEBUG_VIDEOS:
        _require_file(Path(rel_path), "debug video")

    out_dir = os.environ.get("OUT_DIR", "./eval_outputs/dreamzero_wan22_smoke")
    port = int(os.environ.get("PORT", "8000"))
    num_chunks = os.environ.get("NUM_CHUNKS", "1")
    timeout = float(os.environ.get("SERVER_START_TIMEOUT", "1800"))
    image_height = os.environ.get("IMAGE_HEIGHT", "160")
    image_width = os.environ.get("IMAGE_WIDTH", "320")

    server_cmd = [
        sys.executable,
        "eval_utils/serve_dreamzero_wan22.py",
        "--model_path",
        str(resolved_model_path),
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
        out_dir,
    ]
    if tokenizer_dir:
        server_cmd.extend(["--tokenizer_path", tokenizer_dir])

    print("Starting DreamZero Wan2.2 5B server:", " ".join(server_cmd), flush=True)
    server = subprocess.Popen(server_cmd, start_new_session=True)
    try:
        _wait_for_port("127.0.0.1", port, timeout, server)
        print(f"Server is ready on port {port}; running debug client", flush=True)
        subprocess.run(
            [
                sys.executable,
                "test_client_AR.py",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--num-chunks",
                num_chunks,
            ],
            check=True,
        )
        print("DreamZero Wan2.2 5B smoke evaluation completed", flush=True)
    finally:
        _terminate(server)


if __name__ == "__main__":
    main()
