#!/usr/bin/env python3
"""Run a tiny in-domain DROID open-loop check against a DreamZero policy server.

The debug smoke client uses videos from ``debug_image/``. This client instead
samples one or more local LeRobot DROID episodes, sends real camera frames and
real robot state to the websocket server, and writes a compact ground-truth
composite video next to the server's generated video.
"""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import cv2
import imageio
import numpy as np

import eval_utils.policy_server as policy_server
from eval_utils.policy_client import WebsocketClientPolicy


CLIENT_CAMERA_TO_DROID_VIDEO_KEY = {
    "observation/exterior_image_0_left": "observation.images.exterior_image_1_left",
    "observation/exterior_image_1_left": "observation.images.exterior_image_2_left",
    "observation/wrist_image_left": "observation.images.wrist_image_left",
}

RELATIVE_OFFSETS = (-23, -16, -8, 0)
ACTION_HORIZON = 24
DEFAULT_STATE_JOINT_SLICE = slice(7, 14)
DEFAULT_STATE_GRIPPER_SLICE = slice(6, 7)


def _load_json(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_task_texts(meta_dir: Path) -> dict[int, str]:
    tasks_path = meta_dir / "tasks.jsonl"
    if not tasks_path.is_file():
        return {}
    tasks = {}
    for row in _load_jsonl(tasks_path):
        tasks[int(row.get("task_index", 0))] = str(row.get("task", ""))
    return tasks


def _format_lerobot_path(
    root: Path,
    template: str,
    *,
    chunks_size: int,
    episode_index: int,
    video_key: str | None = None,
) -> Path:
    rel = template.format(
        episode_chunk=episode_index // chunks_size,
        episode_index=episode_index,
        video_key=video_key or "",
    )
    return root / rel


def _video_frame_count(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    if count <= 0:
        raise RuntimeError(f"Could not read frame count from {path}")
    return count


def _read_video_frame(path: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame_bgr = cap.read()
    finally:
        cap.release()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"Could not read frame {index} from {path}")
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def _read_camera_frames(
    video_paths: dict[str, Path],
    frame_indices: list[int],
    *,
    target_height: int | None = None,
    target_width: int | None = None,
) -> dict[str, np.ndarray]:
    frames = {}
    for client_key, path in video_paths.items():
        selected = [_read_video_frame(path, i) for i in frame_indices]
        if target_height is not None and target_width is not None:
            selected = [
                cv2.resize(
                    frame,
                    (int(target_width), int(target_height)),
                    interpolation=cv2.INTER_LINEAR,
                )
                for frame in selected
            ]
        arr = np.stack(selected, axis=0)
        frames[client_key] = arr[0] if len(frame_indices) == 1 else arr
    return frames


def _column_exists(table: Any, name: str) -> bool:
    return hasattr(table, "column_names") and name in table.column_names


def _read_row_value(table: Any, source: str, row: int) -> np.ndarray | None:
    if _column_exists(table, source):
        return np.asarray(table.column(source)[row].as_py(), dtype=np.float32)

    if source == "observation.state" and _column_exists(table, "observation"):
        col = table.column("observation")
        arr = col.chunk(0) if getattr(col, "num_chunks", 0) else col
        return np.asarray(arr.field("state")[row].as_py(), dtype=np.float32)

    return None


def _component_from_table(
    table: Any,
    modality: dict[str, Any],
    name: str,
    default_slice: slice,
    row: int,
) -> np.ndarray:
    entry = modality.get("state", {}).get(name, {})
    source = str(entry.get("original_key") or "observation.state")
    start = entry.get("start")
    end = entry.get("end")

    for candidate in (
        source,
        f"observation.state.{name}",
        f"state.{name}",
        name,
    ):
        value = _read_row_value(table, candidate, row)
        if value is None:
            continue
        value = np.asarray(value, dtype=np.float32).reshape(-1)
        if start is not None or end is not None:
            return value[int(start or 0) : None if end is None else int(end)]
        if candidate == source and value.size >= (default_slice.stop or 0):
            return value[default_slice]
        return value

    raise KeyError(
        f"Could not read DROID state component {name!r} from columns {table.column_names}"
    )


def _text_from_table(
    table: Any,
    row: int,
    tasks: dict[int, str],
    prompt_override: str | None,
) -> str:
    if prompt_override:
        return prompt_override
    for column in (
        "annotation.language.language_instruction",
        "annotation.language.language_instruction_2",
        "annotation.language.language_instruction_3",
        "task",
    ):
        if _column_exists(table, column):
            value = table.column(column)[row].as_py()
            if value:
                return str(value)
    if _column_exists(table, "task_index"):
        task_index = int(table.column("task_index")[row].as_py())
        if tasks.get(task_index):
            return tasks[task_index]
    return "Perform the task shown in the video"


def _make_obs(
    *,
    video_paths: dict[str, Path],
    table: Any,
    modality: dict[str, Any],
    tasks: dict[int, str],
    frame_indices: list[int],
    state_frame_index: int,
    prompt_override: str | None,
    session_id: str,
    send_image_height: int | None,
    send_image_width: int | None,
) -> dict[str, Any]:
    obs = _read_camera_frames(
        video_paths,
        frame_indices,
        target_height=send_image_height,
        target_width=send_image_width,
    )
    joint = _component_from_table(
        table,
        modality,
        "joint_position",
        DEFAULT_STATE_JOINT_SLICE,
        state_frame_index,
    )
    gripper = _component_from_table(
        table,
        modality,
        "gripper_position",
        DEFAULT_STATE_GRIPPER_SLICE,
        state_frame_index,
    )
    obs["observation/joint_position"] = joint.astype(np.float32)
    obs["observation/cartesian_position"] = np.zeros(6, dtype=np.float32)
    obs["observation/gripper_position"] = gripper.astype(np.float32)
    obs["prompt"] = _text_from_table(table, state_frame_index, tasks, prompt_override)
    obs["session_id"] = session_id
    return obs


def _build_chunk_schedule(start_frame: int, num_chunks: int) -> list[list[int]]:
    chunks = []
    current_frame = int(start_frame) + 23
    for _ in range(int(num_chunks)):
        chunks.append([max(current_frame + off, 0) for off in RELATIVE_OFFSETS])
        current_frame += ACTION_HORIZON
    return chunks


def _make_droid_composite(
    frames: dict[str, np.ndarray],
    *,
    output_height: int,
    output_width: int,
) -> np.ndarray:
    half_h = output_height // 2
    half_w = output_width // 2
    left = cv2.resize(
        frames["observation/exterior_image_0_left"],
        (half_w, half_h),
        interpolation=cv2.INTER_LINEAR,
    )
    right = cv2.resize(
        frames["observation/exterior_image_1_left"],
        (half_w, half_h),
        interpolation=cv2.INTER_LINEAR,
    )
    wrist = cv2.resize(
        frames["observation/wrist_image_left"],
        (output_width, half_h),
        interpolation=cv2.INTER_LINEAR,
    )
    bottom = np.concatenate([left, right], axis=1)
    return np.concatenate([wrist, bottom], axis=0)


def _save_gt_composite(
    *,
    video_paths: dict[str, Path],
    output_path: Path,
    frame_start: int,
    frame_end: int,
    output_height: int,
    output_width: int,
    fps: int,
) -> None:
    frames = []
    for idx in range(frame_start, frame_end + 1):
        camera_frames = {
            key: _read_video_frame(path, idx) for key, path in video_paths.items()
        }
        frames.append(
            _make_droid_composite(
                camera_frames,
                output_height=output_height,
                output_width=output_width,
            )
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(output_path), frames, fps=fps, codec="libx264")


def _episode_length(row: dict[str, Any]) -> int | None:
    for key in ("episode_length", "length", "num_frames", "num_steps"):
        if row.get(key) is not None:
            return int(row[key])
    return None


def _resolve_episode_video_paths(
    root: Path,
    info: dict[str, Any],
    episode_index: int,
) -> dict[str, Path]:
    chunks_size = int(info.get("chunks_size") or 1000)
    video_template = str(info.get("video_path") or "")
    if not video_template:
        raise RuntimeError("DROID meta/info.json is missing video_path")

    paths = {}
    for client_key, video_key in CLIENT_CAMERA_TO_DROID_VIDEO_KEY.items():
        path = _format_lerobot_path(
            root,
            video_template,
            chunks_size=chunks_size,
            episode_index=episode_index,
            video_key=video_key,
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[client_key] = path
    return paths


def _load_episode_table(root: Path, info: dict[str, Any], episode_index: int) -> Any:
    import pyarrow.parquet as pq

    chunks_size = int(info.get("chunks_size") or 1000)
    data_template = str(info.get("data_path") or "")
    if not data_template:
        raise RuntimeError("DROID meta/info.json is missing data_path")
    parquet_path = _format_lerobot_path(
        root,
        data_template,
        chunks_size=chunks_size,
        episode_index=episode_index,
    )
    if not parquet_path.is_file():
        raise FileNotFoundError(parquet_path)
    return pq.read_table(parquet_path)


def _parse_episode_list(value: str | None) -> list[int]:
    if not value:
        return []
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def _select_episodes(
    *,
    root: Path,
    info: dict[str, Any],
    episodes_meta: list[dict[str, Any]],
    requested: list[int],
    num_episodes: int,
    min_frames: int,
) -> list[int]:
    candidates = requested or [int(row["episode_index"]) for row in episodes_meta]
    selected = []
    by_ep = {int(row["episode_index"]): row for row in episodes_meta}
    for ep in candidates:
        try:
            paths = _resolve_episode_video_paths(root, info, ep)
            available = min(_video_frame_count(p) for p in paths.values())
            meta_len = _episode_length(by_ep.get(ep, {}))
            length = min(available, meta_len) if meta_len else available
            if length <= min_frames:
                logging.info("Skipping episode %s: length=%s <= %s", ep, length, min_frames)
                continue
        except Exception as exc:
            logging.info("Skipping episode %s: %s", ep, exc)
            continue
        selected.append(ep)
        if len(selected) >= num_episodes:
            break
    if not selected:
        raise RuntimeError("No DROID episodes with required videos/frames were found")
    return selected


def _log_action(actions: np.ndarray, dt: float) -> None:
    logging.info(
        "  Action shape: %s, range: [%.4f, %.4f], time: %.2fs",
        actions.shape,
        float(actions.min()),
        float(actions.max()),
        dt,
    )


def run_open_loop(args: argparse.Namespace) -> None:
    import time

    dataset_root = Path(args.dataset_root)
    meta_dir = dataset_root / "meta"
    info = _load_json(meta_dir / "info.json")
    modality_path = meta_dir / "modality.json"
    modality = _load_json(modality_path) if modality_path.is_file() else {}
    episodes_meta = _load_jsonl(meta_dir / "episodes.jsonl")
    tasks = _load_task_texts(meta_dir)

    chunks = _build_chunk_schedule(args.start_frame, args.num_chunks)
    max_required_frame = max([args.start_frame, *[i for chunk in chunks for i in chunk]])
    selected_episodes = _select_episodes(
        root=dataset_root,
        info=info,
        episodes_meta=episodes_meta,
        requested=_parse_episode_list(args.episodes),
        num_episodes=args.num_episodes,
        min_frames=max_required_frame,
    )

    logging.info("Connecting to DreamZero server at %s:%s", args.host, args.port)
    client = WebsocketClientPolicy(host=args.host, port=args.port)
    metadata = client.get_server_metadata()
    server_config = policy_server.PolicyServerConfig(**metadata)
    logging.info("Server config: %s", server_config)
    assert server_config.n_external_cameras == 2
    assert server_config.needs_wrist_camera
    send_image_height = args.send_image_height
    send_image_width = args.send_image_width
    if (send_image_height is None or send_image_width is None) and server_config.image_resolution:
        send_image_height, send_image_width = server_config.image_resolution
    if send_image_height is not None and send_image_width is not None:
        logging.info("Resizing frames sent to server to %sx%s", send_image_height, send_image_width)

    output_dir = Path(args.output_dir)
    gt_dir = output_dir / "droid_gt_composites"
    manifest_path = output_dir / "droid_open_loop_manifest.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "w", encoding="utf-8") as manifest:
        for ordinal, episode_index in enumerate(selected_episodes):
            video_paths = _resolve_episode_video_paths(dataset_root, info, episode_index)
            table = _load_episode_table(dataset_root, info, episode_index)
            session_id = str(uuid.uuid4())
            prompt = _text_from_table(table, args.start_frame, tasks, args.prompt)
            logging.info(
                "Episode %s (%d/%d), session=%s, prompt=%r",
                episode_index,
                ordinal + 1,
                len(selected_episodes),
                session_id,
                prompt,
            )

            gt_path = gt_dir / (
                f"episode_{episode_index:06d}_frames_"
                f"{args.start_frame:04d}_{max_required_frame:04d}_gt_"
                f"{args.image_height}x{args.image_width}.mp4"
            )
            _save_gt_composite(
                video_paths=video_paths,
                output_path=gt_path,
                frame_start=args.start_frame,
                frame_end=max_required_frame,
                output_height=args.image_height,
                output_width=args.image_width,
                fps=args.output_fps,
            )
            logging.info("Saved DROID GT composite to %s", gt_path)

            obs = _make_obs(
                video_paths=video_paths,
                table=table,
                modality=modality,
                tasks=tasks,
                frame_indices=[args.start_frame],
                state_frame_index=args.start_frame,
                prompt_override=args.prompt,
                session_id=session_id,
                send_image_height=send_image_height,
                send_image_width=send_image_width,
            )
            t0 = time.time()
            actions = client.infer(obs)
            _log_action(actions, time.time() - t0)

            for chunk_idx, frame_indices in enumerate(chunks):
                logging.info("Episode %s chunk %d frames %s", episode_index, chunk_idx, frame_indices)
                obs = _make_obs(
                    video_paths=video_paths,
                    table=table,
                    modality=modality,
                    tasks=tasks,
                    frame_indices=frame_indices,
                    state_frame_index=frame_indices[-1],
                    prompt_override=args.prompt,
                    session_id=session_id,
                    send_image_height=send_image_height,
                    send_image_width=send_image_width,
                )
                t0 = time.time()
                actions = client.infer(obs)
                _log_action(actions, time.time() - t0)

            logging.info("Resetting server to flush generated video for episode %s", episode_index)
            client.reset({})
            manifest.write(
                json.dumps(
                    {
                        "episode_index": episode_index,
                        "session_id": session_id,
                        "prompt": prompt,
                        "start_frame": args.start_frame,
                        "num_chunks": args.num_chunks,
                        "max_required_frame": max_required_frame,
                        "gt_composite": str(gt_path),
                    }
                )
                + "\n"
            )
            manifest.flush()
    logging.info("Wrote manifest to %s", manifest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--episodes", default="", help="Comma-separated episode indices; empty means first valid episodes")
    parser.add_argument("--num-episodes", type=int, default=1)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--image-height", type=int, default=160)
    parser.add_argument("--image-width", type=int, default=320)
    parser.add_argument("--send-image-height", type=int, default=None)
    parser.add_argument("--send-image-width", type=int, default=None)
    parser.add_argument("--output-fps", type=int, default=5)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_open_loop(args)


if __name__ == "__main__":
    main()
