"""Cluster wrapper for tiny in-domain DROID open-loop checks on DreamZero-DROID 14B."""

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

    droid_root = Path(
        os.environ.get("DROID_DATA_ROOT", "/data/nas_ray/project/rx/dataset/droid_lerobot")
    )
    _require_nonempty_dir(droid_root, "DROID_DATA_ROOT")
    _require_file(droid_root / "meta/info.json", "DROID LeRobot info.json")
    _require_file(droid_root / "meta/episodes.jsonl", "DROID LeRobot episodes.jsonl")

    out_dir = Path(
        os.environ.get(
            "OUT_DIR",
            "/data/nas_ray/home/robin_wang/dream-zero/checkpoints/dreamzero_14b_droid_open_loop",
        )
    )
    generated_dir = out_dir / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    generated_dir.mkdir(parents=True, exist_ok=True)

    num_gpus = int(os.environ.get("NUM_GPUS", "2"))
    port = int(os.environ.get("PORT", "5000"))
    timeout = float(os.environ.get("SERVER_START_TIMEOUT", "3600"))
    index = os.environ.get("INDEX", "0")
    max_chunk_size = os.environ.get("MAX_CHUNK_SIZE", "")
    num_chunks = os.environ.get("NUM_CHUNKS", "1")
    num_episodes = os.environ.get("NUM_EPISODES", "1")
    start_frame = os.environ.get("DROID_START_FRAME", "0")
    episodes = os.environ.get("DROID_EPISODES", "")
    prompt = os.environ.get("DROID_PROMPT", "")
    send_image_height = os.environ.get("SEND_IMAGE_HEIGHT", "180")
    send_image_width = os.environ.get("SEND_IMAGE_WIDTH", "320")
    gt_image_height = os.environ.get("GT_IMAGE_HEIGHT", "352")
    gt_image_width = os.environ.get("GT_IMAGE_WIDTH", "640")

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
        "--output-dir",
        str(generated_dir),
    ]
    if _env_truthy("ENABLE_DIT_CACHE", True):
        server_cmd.append("--enable-dit-cache")
    if max_chunk_size:
        server_cmd.extend(["--max-chunk-size", max_chunk_size])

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
        "--send-image-height",
        send_image_height,
        "--send-image-width",
        send_image_width,
        "--image-height",
        gt_image_height,
        "--image-width",
        gt_image_width,
    ]
    if episodes:
        client_cmd.extend(["--episodes", episodes])
    if prompt:
        client_cmd.extend(["--prompt", prompt])

    print("Starting DreamZero-DROID 14B server:", " ".join(server_cmd), flush=True)
    server = subprocess.Popen(server_cmd, cwd=repo_root, start_new_session=True)
    try:
        _wait_for_port("127.0.0.1", port, timeout, server)
        print("Server ready; running DROID open-loop client:", " ".join(client_cmd), flush=True)
        subprocess.run(client_cmd, cwd=repo_root, check=True)
        print(f"DreamZero-DROID 14B DROID open-loop outputs saved under {out_dir}", flush=True)
    finally:
        _terminate(server)


if __name__ == "__main__":
    main()
