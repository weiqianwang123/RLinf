"""Cluster smoke test for the released DreamZero-DROID 14B checkpoint.

This wrapper is intended for an md_ai_kit Git workspace job. It starts the
14B distributed inference server from README, waits until the websocket port is
reachable, runs the repository's lightweight debug-video client, and then
shuts the server down.

Required environment variables:
  MODEL_PATH: DreamZero-DROID 14B checkpoint directory.

Optional environment variables:
  NUM_GPUS: number of GPUs/ranks for torch.distributed.run, default 2.
  PORT: websocket server port, default 5000.
  NUM_CHUNKS: number of debug chunks sent after the first frame, default 1.
  SERVER_START_TIMEOUT: seconds to wait for the server port, default 3600.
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


def _require_path(path: str, label: str) -> None:
    if not Path(path).exists():
        raise RuntimeError(f"{label} does not exist: {path}")


def _env_truthy(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    os.chdir(repo_root)

    model_path = os.environ.get("MODEL_PATH")
    if not model_path:
        raise RuntimeError("MODEL_PATH must point to a DreamZero-DROID 14B checkpoint")
    _require_path(model_path, "MODEL_PATH")

    for rel_path in DEBUG_VIDEOS:
        _require_path(rel_path, "debug video")

    num_gpus = int(os.environ.get("NUM_GPUS", "2"))
    port = int(os.environ.get("PORT", "5000"))
    num_chunks = os.environ.get("NUM_CHUNKS", "1")
    timeout = float(os.environ.get("SERVER_START_TIMEOUT", "3600"))
    index = os.environ.get("INDEX", "0")
    max_chunk_size = os.environ.get("MAX_CHUNK_SIZE", "")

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
        model_path,
        "--index",
        index,
    ]
    if _env_truthy("ENABLE_DIT_CACHE", True):
        server_cmd.append("--enable-dit-cache")
    if max_chunk_size:
        server_cmd.extend(["--max-chunk-size", max_chunk_size])

    print("Starting DreamZero-DROID 14B server:", " ".join(server_cmd), flush=True)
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
        print("DreamZero-DROID 14B smoke evaluation completed", flush=True)
    finally:
        _terminate(server)


if __name__ == "__main__":
    main()
