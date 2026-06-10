#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert KinDER Motion2D demonstrations into a LeRobot v2 parquet dataset.

The converter replays raw KinDER ``.p`` demonstrations, renders one RGB view per
action step, stores the robot-only state slice ``full_state[:9]``, and preserves
all 5 action dimensions. Images are stored directly in parquet as PNG bytes so
the first DreamZero smoke does not depend on mp4 decoding.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image


DEFAULT_PROMPT = (
    "A top-down 2D navigation scene. The round purple robot moves through the "
    "maze, avoids all black wall obstacles, and reaches the blue square goal on "
    "the right. Keep the same simple white background, black walls, purple "
    "circular robot, and blue square target. The robot should move smoothly and "
    "must not pass through obstacles."
)
ROBOT_STATE_NAMES = [
    "x",
    "y",
    "theta",
    "base_radius",
    "arm_joint",
    "arm_length",
    "vacuum",
    "gripper_height",
    "gripper_width",
]
ACTION_NAMES = ["dx", "dy", "dtheta", "darm", "vac"]


def _add_kinder_to_path(kinder_root: Path) -> None:
    for path in (kinder_root / "src", kinder_root):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def _load_demo(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        try:
            import dill
        except ImportError as exc:
            raise RuntimeError(
                f"Failed to load {path} with pickle, and dill is not installed."
            ) from exc
        with path.open("rb") as f:
            return dill.load(f)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _png_bytes(frame: np.ndarray) -> bytes:
    with io.BytesIO() as buffer:
        Image.fromarray(frame).save(buffer, format="PNG")
        return buffer.getvalue()


def _resize_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[:2] == (height, width):
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def _stats(values: np.ndarray) -> dict[str, list[float]]:
    if values.ndim != 2 or values.shape[0] == 0:
        raise ValueError(f"Expected non-empty [N, D] array, got {values.shape}")
    arr = values.astype(np.float64, copy=False)
    return {
        "min": np.min(arr, axis=0).tolist(),
        "max": np.max(arr, axis=0).tolist(),
        "mean": np.mean(arr, axis=0).tolist(),
        "std": np.std(arr, axis=0).tolist(),
        "q01": np.quantile(arr, 0.01, axis=0).tolist(),
        "q99": np.quantile(arr, 0.99, axis=0).tolist(),
    }


def _discover_demos(demo_root: Path, passages: list[int]) -> dict[int, list[Path]]:
    demos: dict[int, list[Path]] = {}
    for passage in passages:
        env_dir = demo_root / f"Motion2D-p{passage}"
        if not env_dir.is_dir():
            raise FileNotFoundError(f"Missing KinDER demo directory: {env_dir}")
        paths = sorted(p for p in env_dir.rglob("*.p") if p.is_file())
        if not paths:
            raise FileNotFoundError(f"No .p demos found under {env_dir}")
        demos[passage] = paths
    return demos


def _select_round_robin(demos: dict[int, list[Path]], max_episodes: int) -> list[Path]:
    selected: list[Path] = []
    passages = sorted(demos)
    cursor = {p: 0 for p in passages}
    while len(selected) < max_episodes:
        progressed = False
        for passage in passages:
            idx = cursor[passage]
            if idx >= len(demos[passage]):
                continue
            selected.append(demos[passage][idx])
            cursor[passage] += 1
            progressed = True
            if len(selected) >= max_episodes:
                break
        if not progressed:
            break
    return selected


def _replay_demo(
    demo_path: Path,
    *,
    kinder_root: Path,
    image_height: int,
    image_width: int,
    task: str,
    task_index: int,
    max_steps_per_episode: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    _add_kinder_to_path(kinder_root)
    import kinder

    kinder.register_all_environments()
    demo = _load_demo(demo_path)
    env_id = str(demo["env_id"])
    if "Motion2D" not in env_id:
        raise ValueError(f"Expected Motion2D demo, got env_id={env_id!r}")

    actions = list(demo["actions"])
    if max_steps_per_episode is not None:
        actions = actions[: int(max_steps_per_episode)]

    env = kinder.make(env_id, render_mode="rgb_array", allow_state_access=True)
    rows: list[dict[str, Any]] = []
    rewards: list[float] = []
    terminated = False
    truncated = False
    try:
        env.reset(seed=int(demo["seed"]))
        state_env = env.unwrapped if hasattr(env, "unwrapped") else env
        for frame_index, action in enumerate(actions):
            frame = _resize_frame(env.render(), image_height, image_width)
            state = np.asarray(state_env.get_state(), dtype=np.float32)[:9]
            action_arr = np.asarray(action, dtype=np.float32)
            if state.shape != (9,):
                raise ValueError(f"Expected robot state shape (9,), got {state.shape}")
            if action_arr.shape != (5,):
                raise ValueError(f"Expected action shape (5,), got {action_arr.shape}")
            rows.append(
                {
                    "image": {
                        "bytes": _png_bytes(frame),
                        "path": f"image/frame_{frame_index:06d}.png",
                    },
                    "state": state.tolist(),
                    "actions": action_arr.tolist(),
                    "task": task,
                    "task_index": int(task_index),
                    "frame_index": int(frame_index),
                    "timestamp": float(frame_index) / float(env.metadata.get("render_fps", 20)),
                    "done": False,
                }
            )
            _, reward, terminated, truncated, _ = env.step(action_arr)
            rewards.append(float(reward))
            if terminated or truncated:
                break
    finally:
        env.close()

    if not rows:
        raise RuntimeError(f"Demo produced no rows: {demo_path}")
    rows[-1]["done"] = bool(terminated or truncated)
    meta = {
        "source_demo": str(demo_path),
        "env_id": env_id,
        "seed": int(demo["seed"]),
        "num_demo_actions": int(len(demo["actions"])),
        "num_rows": int(len(rows)),
        "total_reward": float(sum(rewards)),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
    return rows, meta


def _write_episode_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
        [
            pa.field(
                "image",
                pa.struct(
                    [
                        pa.field("bytes", pa.binary()),
                        pa.field("path", pa.string()),
                    ]
                ),
            ),
            pa.field("state", pa.list_(pa.float32(), 9)),
            pa.field("actions", pa.list_(pa.float32(), 5)),
            pa.field("task", pa.string()),
            pa.field("task_index", pa.int64()),
            pa.field("episode_index", pa.int64()),
            pa.field("frame_index", pa.int64()),
            pa.field("timestamp", pa.float32()),
            pa.field("done", pa.bool_()),
        ]
    )
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, path, compression="zstd")


def _build_info(
    *,
    total_episodes: int,
    total_frames: int,
    fps: int,
    image_height: int,
    image_width: int,
) -> dict[str, Any]:
    return {
        "codebase_version": "v2.1",
        "robot_type": "kinder_motion2d",
        "fps": int(fps),
        "total_episodes": int(total_episodes),
        "total_frames": int(total_frames),
        "total_tasks": 1,
        "total_videos": 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "splits": {"train": f"0:{int(total_episodes)}"},
        "features": {
            "image": {
                "dtype": "image",
                "shape": [int(image_height), int(image_width), 3],
                "names": ["height", "width", "channel"],
            },
            "state": {
                "dtype": "float32",
                "shape": [9],
                "names": list(ROBOT_STATE_NAMES),
            },
            "actions": {
                "dtype": "float32",
                "shape": [5],
                "names": list(ACTION_NAMES),
            },
            "task": {"dtype": "string", "shape": [1], "names": ["task"]},
            "task_index": {"dtype": "int64", "shape": [1], "names": ["task_index"]},
            "episode_index": {
                "dtype": "int64",
                "shape": [1],
                "names": ["episode_index"],
            },
            "frame_index": {"dtype": "int64", "shape": [1], "names": ["frame_index"]},
            "timestamp": {"dtype": "float32", "shape": [1], "names": ["timestamp"]},
            "done": {"dtype": "bool", "shape": [1], "names": ["done"]},
        },
    }


def _write_dreamzero_metadata(
    path: Path,
    *,
    state_stats: dict[str, list[float]],
    action_stats: dict[str, list[float]],
    fps: int,
    image_height: int,
    image_width: int,
) -> None:
    metadata = {
        "kinder_motion2d": {
            "statistics": {
                "state": {"state": state_stats},
                "action": {"actions": action_stats},
            },
            "modalities": {
                "video": {
                    "image": {
                        # Groot VideoToTensor checks THWC input as (W, H).
                        "resolution": [int(image_width), int(image_height)],
                        "channels": 3,
                        "fps": float(fps),
                    }
                },
                "state": {
                    "state": {
                        "absolute": True,
                        "rotation_type": None,
                        "shape": [9],
                        "continuous": True,
                    }
                },
                "action": {
                    "actions": {
                        "absolute": True,
                        "rotation_type": None,
                        "shape": [5],
                        "continuous": True,
                    }
                },
            },
            "embodiment_tag": "kinder_motion2d",
        }
    }
    _write_json(path, metadata)


def convert(args: argparse.Namespace) -> None:
    kinder_root = Path(args.kinder_root).expanduser().resolve()
    demo_root = Path(args.demo_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output exists: {output_root}. Pass --overwrite to replace it."
            )
        shutil.rmtree(output_root)

    demos = _discover_demos(demo_root, args.passages)
    selected = _select_round_robin(demos, args.max_episodes)
    if len(selected) < args.max_episodes:
        raise RuntimeError(
            f"Only selected {len(selected)} episodes, requested {args.max_episodes}"
        )

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_rows: list[dict[str, Any]] = []
    conversion_rows: list[dict[str, Any]] = []
    total_frames = 0

    for episode_index, demo_path in enumerate(selected):
        rows, meta = _replay_demo(
            demo_path,
            kinder_root=kinder_root,
            image_height=args.image_height,
            image_width=args.image_width,
            task=args.task,
            task_index=0,
            max_steps_per_episode=args.max_steps_per_episode,
        )
        for row in rows:
            row["episode_index"] = int(episode_index)
        parquet_path = (
            output_root
            / "data"
            / f"chunk-{episode_index // 1000:03d}"
            / f"episode_{episode_index:06d}.parquet"
        )
        _write_episode_parquet(parquet_path, rows)

        states = np.asarray([row["state"] for row in rows], dtype=np.float32)
        actions = np.asarray([row["actions"] for row in rows], dtype=np.float32)
        all_states.append(states)
        all_actions.append(actions)

        episode_rows.append(
            {
                "episode_index": int(episode_index),
                "tasks": [args.task],
                "length": int(len(rows)),
                "episode_length": int(len(rows)),
            }
        )
        conversion_rows.append({"episode_index": int(episode_index), **meta})
        total_frames += len(rows)
        print(
            f"[{episode_index:03d}] {meta['env_id']} seed={meta['seed']} "
            f"rows={len(rows)} source={demo_path}",
            flush=True,
        )

    state_array = np.concatenate(all_states, axis=0)
    action_array = np.concatenate(all_actions, axis=0)
    state_stats = _stats(state_array)
    action_stats = _stats(action_array)

    info = _build_info(
        total_episodes=len(selected),
        total_frames=total_frames,
        fps=args.fps,
        image_height=args.image_height,
        image_width=args.image_width,
    )
    modality = {
        "video": {"image": {"original_key": "image"}},
        "state": {"state": {"original_key": "state", "start": 0, "end": 9}},
        "action": {"actions": {"original_key": "actions", "start": 0, "end": 5}},
        "annotation": {"task": {"original_key": "task"}},
    }
    stats = {
        "state": state_stats,
        "actions": action_stats,
        "state.state": state_stats,
        "action.actions": action_stats,
    }

    meta_dir = output_root / "meta"
    _write_json(meta_dir / "info.json", info)
    _write_json(meta_dir / "modality.json", modality)
    _write_json(meta_dir / "stats.json", stats)
    _write_jsonl(meta_dir / "episodes.jsonl", episode_rows)
    _write_jsonl(meta_dir / "tasks.jsonl", [{"task_index": 0, "task": args.task}])
    _write_jsonl(meta_dir / "conversion.jsonl", conversion_rows)
    _write_dreamzero_metadata(
        output_root / "metadata.json",
        state_stats=state_stats,
        action_stats=action_stats,
        fps=args.fps,
        image_height=args.image_height,
        image_width=args.image_width,
    )

    print(f"Wrote KinDER Motion2D LeRobot dataset: {output_root}", flush=True)
    print(f"episodes={len(selected)} frames={total_frames}", flush=True)
    print(f"state_shape={state_array.shape} action_shape={action_array.shape}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    default_kinder_root = os.getenv(
        "KINDER_ROOT",
        "/data/nas_ray/home/robin_wang/kindergarden",
    )
    parser.add_argument("--kinder-root", default=default_kinder_root)
    parser.add_argument(
        "--demo-root",
        default=os.getenv("KINDER_DEMO_ROOT", str(Path(default_kinder_root) / "demos")),
    )
    parser.add_argument(
        "--output-root",
        default="/data/nas_ray/home/robin_wang/dream-zero/data/kinder_motion2d_10eps",
    )
    parser.add_argument("--passages", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-episodes", type=int, default=10)
    parser.add_argument("--max-steps-per-episode", type=int, default=None)
    parser.add_argument("--image-height", type=int, default=160)
    parser.add_argument("--image-width", type=int, default=320)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--task", default=DEFAULT_PROMPT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    convert(parse_args())


if __name__ == "__main__":
    main()
