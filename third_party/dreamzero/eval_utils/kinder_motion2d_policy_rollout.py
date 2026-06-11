#!/usr/bin/env python3
"""Run one KinDER Motion2D episode with an RLinf DreamZero checkpoint."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import sys
from typing import Any

import cv2
import dill as pkl
import imageio
import numpy as np
import torch


DEFAULT_PROMPT = (
    "A top-down 2D navigation scene. The round purple robot moves through the "
    "maze, avoids all black wall obstacles, and reaches the blue square goal on "
    "the right. Keep the same simple white background, black walls, purple "
    "circular robot, and blue square target. The robot should move smoothly and "
    "must not pass through obstacles."
)


def _parse_int_list(value: str | None, fallback: list[int]) -> list[int]:
    if value is None or not str(value).strip():
        return fallback
    normalized = str(value).replace(",", " ")
    return [int(part) for part in normalized.split()]


def _parse_bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _grid_for_frame(image_height: int, image_width: int, frame_seqlen: int) -> tuple[int, int]:
    # Wan VAE38 downsamples by 16x and DiT patch embedding uses stride 2x2 on
    # latent features. For 160x320 this gives a 5x10 token grid per frame.
    patch_h = max(1, image_height // 32)
    patch_w = max(1, image_width // 32)
    if patch_h * patch_w == frame_seqlen:
        return patch_h, patch_w
    factors = [
        (h, frame_seqlen // h)
        for h in range(1, int(math.sqrt(frame_seqlen)) + 1)
        if frame_seqlen % h == 0
    ]
    if not factors:
        return 1, frame_seqlen
    aspect = image_width / max(1, image_height)
    return min(factors, key=lambda hw: abs((hw[1] / hw[0]) - aspect))


def _attention_record_to_heatmap(
    record: dict[str, Any],
    image_height: int,
    image_width: int,
    temporal_mode: str = "current",
    head_select: str = "mean",
    head_index: int | None = None,
    map_mode: str = "raw",
    drop_top_left_patches: int = 0,
) -> np.ndarray | None:
    head_vectors = _attention_record_to_head_vectors(record)
    if head_vectors is None:
        return None
    if head_index is not None:
        head_index = int(np.clip(head_index, 0, head_vectors.shape[0] - 1))
        tensor = head_vectors[head_index]
    elif head_select == "mean":
        tensor = head_vectors.mean(dim=0)
    elif head_select == "lowest_entropy":
        probs = head_vectors / head_vectors.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
        tensor = head_vectors[int(torch.argmin(entropy).item())]
    elif head_select == "max_peak":
        tensor = head_vectors[int(torch.argmax(head_vectors.max(dim=-1).values).item())]
    elif head_select == "best_non_sink":
        # Without geometry this is only an approximation; the full best head
        # selection is done in _attention_head_stats().
        probs = head_vectors / head_vectors.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        entropy = -(probs.clamp_min(1e-12) * probs.clamp_min(1e-12).log()).sum(dim=-1)
        tensor = head_vectors[int(torch.argmin(entropy).item())]
    else:
        raise ValueError(f"Unknown attention head selection: {head_select}")
    return _attention_vector_to_heatmap(
        record,
        tensor,
        image_height,
        image_width,
        temporal_mode=temporal_mode,
        map_mode=map_mode,
        drop_top_left_patches=drop_top_left_patches,
    )


def _attention_record_to_head_vectors(record: dict[str, Any]) -> torch.Tensor | None:
    attn = record.get("attention")
    if attn is None:
        return None
    tensor = attn.float() if torch.is_tensor(attn) else torch.as_tensor(attn, dtype=torch.float32)
    if tensor.ndim == 1:
        return tensor.unsqueeze(0)
    if tensor.ndim == 2:
        # When ATTENTION_HEAD_AGG=none and action_mode is first/mean this is
        # [num_heads, video_tokens]. With head aggregation it may be [action, video],
        # but treating rows independently is still useful for diagnostics.
        return tensor
    if tensor.ndim == 3:
        # [num_heads, action_tokens, video_tokens] -> mean over action tokens.
        return tensor.mean(dim=1)
    while tensor.ndim > 3:
        tensor = tensor.mean(dim=0)
    return tensor.reshape(-1, tensor.shape[-1])


def _attention_vector_to_heatmap(
    record: dict[str, Any],
    tensor: torch.Tensor,
    image_height: int,
    image_width: int,
    temporal_mode: str = "current",
    map_mode: str = "raw",
    drop_top_left_patches: int = 0,
) -> np.ndarray | None:
    frame_seqlen = int(record.get("frame_seqlen") or 0)
    if frame_seqlen <= 0:
        return None
    num_tokens = min(int(tensor.numel()), int(record.get("num_video_tokens", tensor.numel())))
    num_frames = max(1, num_tokens // frame_seqlen)
    usable = num_frames * frame_seqlen
    if usable <= 0:
        return None
    patch_h, patch_w = _grid_for_frame(image_height, image_width, frame_seqlen)
    values = tensor[:usable].reshape(num_frames, patch_h, patch_w).numpy()
    if drop_top_left_patches > 0:
        n = min(drop_top_left_patches, patch_h, patch_w)
        values[:, :n, :n] = 0.0
    if map_mode == "sink_suppressed":
        baseline = np.median(values, axis=(1, 2), keepdims=True)
        values = np.maximum(values - baseline, 0.0)
    elif map_mode == "zscore":
        mean = values.mean(axis=(1, 2), keepdims=True)
        std = values.std(axis=(1, 2), keepdims=True)
        values = np.maximum((values - mean) / np.maximum(std, 1e-6), 0.0)
    elif map_mode == "raw":
        pass
    else:
        raise ValueError(f"Unknown attention map mode: {map_mode}")
    if temporal_mode == "last":
        grid = values[-1]
    elif temporal_mode == "mean":
        grid = values.mean(axis=0)
    else:
        # At current_start_frame=1, the first frame in the KV cache is the rendered
        # observation frame used as conditioning. This is the most interpretable
        # spatial map for Motion2D diagnostics.
        grid = values[0]
    heatmap = cv2.resize(grid, (image_width, image_height), interpolation=cv2.INTER_CUBIC)
    heatmap = np.maximum(heatmap, 0)
    total = float(heatmap.sum())
    if total > 0:
        heatmap = heatmap / total
    return heatmap.astype(np.float32)


def _choose_attention_record(
    records: list[dict[str, Any]],
    layer: int | None = None,
    denoise_label: str | None = None,
) -> dict[str, Any] | None:
    if not records:
        return None
    candidates = records
    if layer is not None:
        candidates = [r for r in candidates if r.get("layer") == layer]
    if denoise_label is not None:
        labeled = [r for r in candidates if r.get("denoise_label") == denoise_label]
        if labeled:
            candidates = labeled
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda r: (
            int(r.get("denoise_index") if r.get("denoise_index") is not None else -1),
            int(r.get("layer") if r.get("layer") is not None else -1),
        ),
    )


def _normalize_image_map(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    lo = float(np.nanmin(values)) if values.size else 0.0
    hi = float(np.nanmax(values)) if values.size else 0.0
    if hi <= lo:
        return np.zeros_like(values, dtype=np.float32)
    return ((values - lo) / (hi - lo)).astype(np.float32)


def _overlay_heatmap(frame: np.ndarray, heatmap: np.ndarray | None, alpha: float = 0.45) -> np.ndarray:
    if heatmap is None:
        return frame.copy()
    heat = (_normalize_image_map(heatmap) * 255).astype(np.uint8)
    color = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(frame, 1.0 - alpha, color, alpha, 0)


def _put_label(frame: np.ndarray, label: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (255, 255, 255), -1)
    cv2.putText(
        out,
        label,
        (6, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    return out


def _compose_side_by_side(left: np.ndarray, right: np.ndarray, step: int) -> np.ndarray:
    height = left.shape[0]
    if right.shape[0] != height:
        right = cv2.resize(right, (right.shape[1] * height // right.shape[0], height))
    left = _put_label(left, f"real rollout step {step}")
    right = _put_label(right, "model predicted chunk")
    return np.concatenate([left, right], axis=1)


def _object_state(env: Any):
    base = env.unwrapped if hasattr(env, "unwrapped") else env
    obj_env = getattr(base, "_object_centric_env", None)
    if obj_env is not None and hasattr(obj_env, "get_state"):
        try:
            return obj_env.get_state()
        except Exception:
            return getattr(obj_env, "_current_state", None)
    return None


def _world_to_pixel(x: float, y: float, height: int, width: int) -> tuple[int, int]:
    col = int(round(np.clip(x / 2.5, 0.0, 1.0) * (width - 1)))
    row = int(round((1.0 - np.clip(y / 2.5, 0.0, 1.0)) * (height - 1)))
    return row, col


def _draw_world_rect(mask: np.ndarray, rect: dict[str, float], pad: float = 0.0) -> None:
    height, width = mask.shape
    x0 = rect["x"] - pad
    x1 = rect["x"] + rect["width"] + pad
    y0 = rect["y"] - pad
    y1 = rect["y"] + rect["height"] + pad
    r0, c0 = _world_to_pixel(x0, y1, height, width)
    r1, c1 = _world_to_pixel(x1, y0, height, width)
    cv2.rectangle(mask, (c0, r0), (c1, r1), 1, thickness=-1)


def _draw_world_circle(mask: np.ndarray, x: float, y: float, radius: float) -> None:
    height, width = mask.shape
    row, col = _world_to_pixel(x, y, height, width)
    radius_px = int(round(radius / 2.5 * min(height, width)))
    cv2.circle(mask, (col, row), max(1, radius_px), 1, thickness=-1)


def _extract_geometry(env: Any, frame: np.ndarray) -> dict[str, Any]:
    height, width = frame.shape[:2]
    geometry: dict[str, Any] = {
        "robot": None,
        "goal": None,
        "obstacles": [],
        "robot_mask": np.zeros((height, width), dtype=np.uint8),
        "goal_mask": np.zeros((height, width), dtype=np.uint8),
        "obstacle_mask": np.zeros((height, width), dtype=np.uint8),
    }
    state = _object_state(env)
    if state is not None:
        for obj in state:
            name = getattr(obj, "name", "")
            try:
                if name == "robot":
                    robot = {
                        "x": float(state.get(obj, "x")),
                        "y": float(state.get(obj, "y")),
                        "radius": float(state.get(obj, "base_radius")),
                    }
                    geometry["robot"] = robot
                    _draw_world_circle(
                        geometry["robot_mask"],
                        robot["x"],
                        robot["y"],
                        robot["radius"] * 1.5,
                    )
                elif name == "target_region":
                    goal = {
                        "x": float(state.get(obj, "x")),
                        "y": float(state.get(obj, "y")),
                        "width": float(state.get(obj, "width")),
                        "height": float(state.get(obj, "height")),
                    }
                    geometry["goal"] = goal
                    _draw_world_rect(geometry["goal_mask"], goal, pad=0.05)
                elif name.startswith("obstacle"):
                    obstacle = {
                        "name": name,
                        "x": float(state.get(obj, "x")),
                        "y": float(state.get(obj, "y")),
                        "width": float(state.get(obj, "width")),
                        "height": float(state.get(obj, "height")),
                    }
                    geometry["obstacles"].append(obstacle)
                    _draw_world_rect(geometry["obstacle_mask"], obstacle, pad=0.08)
            except Exception:
                continue
    if not geometry["obstacles"]:
        dark = (frame[..., 0] < 40) & (frame[..., 1] < 40) & (frame[..., 2] < 40)
        geometry["obstacle_mask"] = dark.astype(np.uint8)
    return geometry


def _astar_path_mask(geometry: dict[str, Any], height: int, width: int) -> np.ndarray:
    path_mask = np.zeros((height, width), dtype=np.uint8)
    robot = geometry.get("robot")
    goal = geometry.get("goal")
    if robot is None or goal is None:
        return path_mask
    occ = geometry["obstacle_mask"].astype(bool)
    start = _world_to_pixel(robot["x"], robot["y"], height, width)
    goal_center = (
        goal["x"] + goal["width"] / 2.0,
        goal["y"] + goal["height"] / 2.0,
    )
    target = _world_to_pixel(goal_center[0], goal_center[1], height, width)
    scale = max(1, height // 80)
    small_occ = cv2.resize(
        occ.astype(np.uint8),
        (max(2, width // scale), max(2, height // scale)),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    start_s = (min(small_occ.shape[0] - 1, start[0] // scale), min(small_occ.shape[1] - 1, start[1] // scale))
    target_s = (min(small_occ.shape[0] - 1, target[0] // scale), min(small_occ.shape[1] - 1, target[1] // scale))
    import heapq

    frontier: list[tuple[float, tuple[int, int]]] = [(0.0, start_s)]
    came_from: dict[tuple[int, int], tuple[int, int] | None] = {start_s: None}
    cost: dict[tuple[int, int], float] = {start_s: 0.0}
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    while frontier:
        _, current = heapq.heappop(frontier)
        if current == target_s:
            break
        for dr, dc in neighbors:
            nr, nc = current[0] + dr, current[1] + dc
            if nr < 0 or nc < 0 or nr >= small_occ.shape[0] or nc >= small_occ.shape[1]:
                continue
            if small_occ[nr, nc]:
                continue
            new_cost = cost[current] + 1.0
            nxt = (nr, nc)
            if nxt not in cost or new_cost < cost[nxt]:
                cost[nxt] = new_cost
                priority = new_cost + abs(nr - target_s[0]) + abs(nc - target_s[1])
                heapq.heappush(frontier, (priority, nxt))
                came_from[nxt] = current
    if target_s not in came_from:
        return path_mask
    current = target_s
    while current is not None:
        rr = min(height - 1, current[0] * scale)
        cc = min(width - 1, current[1] * scale)
        cv2.circle(path_mask, (cc, rr), max(2, scale * 2), 1, thickness=-1)
        current = came_from[current]
    return path_mask


def _attention_stats(
    heatmap: np.ndarray | None,
    geometry: dict[str, Any],
) -> dict[str, float]:
    if heatmap is None:
        return {}
    hmap = np.asarray(heatmap, dtype=np.float64)
    total = hmap.sum()
    if total <= 0:
        return {}
    hmap = hmap / total
    height, width = hmap.shape
    obstacle = geometry["obstacle_mask"].astype(bool)
    obstacle_boundary = cv2.dilate(
        obstacle.astype(np.uint8),
        np.ones((7, 7), dtype=np.uint8),
        iterations=1,
    ).astype(bool)
    goal = geometry["goal_mask"].astype(bool)
    robot = geometry["robot_mask"].astype(bool)
    corridor = _astar_path_mask(geometry, height, width).astype(bool)
    explained = obstacle_boundary | goal | robot | corridor
    yy, xx = np.indices((height, width))
    centroid_r = float((hmap * yy).sum())
    centroid_c = float((hmap * xx).sum())
    if corridor.any():
        path_coords = np.column_stack(np.nonzero(corridor))
        distances = np.sqrt(
            (path_coords[:, 0] - centroid_r) ** 2 + (path_coords[:, 1] - centroid_c) ** 2
        )
        centroid_path_distance = float(distances.min())
    else:
        centroid_path_distance = float("nan")
    nonzero = hmap[hmap > 0]
    entropy = float(-(nonzero * np.log(nonzero + 1e-12)).sum())
    return {
        "goal_attention_mass": float(hmap[goal].sum()),
        "obstacle_attention_mass": float(hmap[obstacle_boundary].sum()),
        "free_corridor_attention_mass": float(hmap[corridor].sum()),
        "robot_local_attention_mass": float(hmap[robot].sum()),
        "background_attention_mass": float(hmap[~explained].sum()),
        "attention_entropy": entropy,
        "attention_centroid_distance_to_path": centroid_path_distance,
    }


def _sink_mask(
    image_height: int,
    image_width: int,
    patch_h: int,
    patch_w: int,
    drop_top_left_patches: int,
) -> np.ndarray:
    mask = np.zeros((image_height, image_width), dtype=bool)
    n = max(1, min(drop_top_left_patches, patch_h, patch_w))
    row_end = int(math.ceil(image_height * n / patch_h))
    col_end = int(math.ceil(image_width * n / patch_w))
    mask[:row_end, :col_end] = True
    return mask


def _attention_head_stats(
    record: dict[str, Any] | None,
    geometry: dict[str, Any],
    image_height: int,
    image_width: int,
    temporal_mode: str,
    sink_patches: int,
    episode: str,
    env_id: str,
    seed: int,
    step: int,
) -> tuple[list[dict[str, Any]], int | None]:
    if record is None:
        return [], None
    head_vectors = _attention_record_to_head_vectors(record)
    if head_vectors is None:
        return [], None
    frame_seqlen = int(record.get("frame_seqlen") or 0)
    if frame_seqlen <= 0:
        return [], None
    patch_h, patch_w = _grid_for_frame(image_height, image_width, frame_seqlen)
    sink = _sink_mask(image_height, image_width, patch_h, patch_w, sink_patches)
    rows: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_head: int | None = None
    for head_idx, vector in enumerate(head_vectors):
        raw_heatmap = _attention_vector_to_heatmap(
            record,
            vector,
            image_height,
            image_width,
            temporal_mode=temporal_mode,
            map_mode="raw",
            drop_top_left_patches=0,
        )
        if raw_heatmap is None:
            continue
        stats = _attention_stats(raw_heatmap, geometry)
        if not stats:
            continue
        sink_mass = float(raw_heatmap[sink].sum())
        region_mass = (
            stats.get("goal_attention_mass", 0.0)
            + stats.get("obstacle_attention_mass", 0.0)
            + stats.get("free_corridor_attention_mass", 0.0)
            + stats.get("robot_local_attention_mass", 0.0)
        )
        background = stats.get("background_attention_mass", 0.0)
        entropy = stats.get("attention_entropy", 0.0)
        max_entropy = math.log(max(2, raw_heatmap.size))
        entropy_norm = entropy / max_entropy
        score = region_mass - 1.5 * sink_mass - 0.5 * background - 0.1 * entropy_norm
        row = {
            "episode": episode,
            "env_id": env_id,
            "seed": seed,
            "step": step,
            "layer": record.get("layer"),
            "denoise_index": record.get("denoise_index"),
            "denoise_label": record.get("denoise_label"),
            "head": head_idx,
            "head_score": float(score),
            "sink_attention_mass": sink_mass,
            **stats,
        }
        rows.append(row)
        if score > best_score:
            best_score = score
            best_head = head_idx
    return rows, best_head


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _reset_action_head_runtime(model: torch.nn.Module) -> None:
    if hasattr(model, "action_head"):
        model.action_head.language = None
        model.action_head.current_start_frame = 0


def _intervention_token_indices(
    values: torch.Tensor,
    fraction: float,
) -> tuple[list[int], list[int]]:
    values = values.float().flatten()
    if values.numel() < 2:
        return [], []
    fraction = float(np.clip(fraction, 1.0 / float(values.numel()), 1.0))
    k = max(1, min(values.numel(), int(round(values.numel() * fraction))))
    high = torch.topk(values, k=k).indices.cpu().tolist()
    low = torch.topk(-values, k=k).indices.cpu().tolist()
    return high, low


def _run_token_intervention(
    model: torch.nn.Module,
    args: argparse.Namespace,
    env_obs: dict[str, Any],
    baseline_action: np.ndarray,
    heat_record: dict[str, Any],
    token_indices: list[int],
) -> float:
    if not token_indices:
        return 0.0
    _configure_attention(
        model,
        args,
        collector=None,
        intervention={
            "mode": args.attention_intervention,
            "token_indices": token_indices,
            "layer": heat_record.get("layer"),
            "denoise_index": heat_record.get("denoise_index"),
        },
    )
    _reset_action_head_runtime(model)
    pred_actions, _ = model.predict_action_batch(
        env_obs,
        mode="eval",
        return_video_pred=False,
        return_attention_debug=False,
    )
    _configure_attention(model, args, collector=None, intervention=None)
    _reset_action_head_runtime(model)
    return float(np.linalg.norm(np.asarray(pred_actions[0, 0]) - baseline_action))


def _candidate_attention_heads(
    head_vectors: torch.Tensor,
    head_stats_rows: list[dict[str, Any]],
    top_k: int,
) -> list[int]:
    scores = {
        int(row["head"]): float(row.get("head_score", float("-inf")))
        for row in head_stats_rows
        if row.get("head") is not None
    }
    heads = list(range(int(head_vectors.shape[0])))
    heads.sort(key=lambda head: scores.get(head, float("-inf")), reverse=True)
    if top_k > 0:
        heads = heads[: min(top_k, len(heads))]
    return heads


def _run_causal_head_selection(
    model: torch.nn.Module,
    args: argparse.Namespace,
    env_obs: dict[str, Any],
    baseline_action: np.ndarray,
    heat_record: dict[str, Any] | None,
    head_stats_rows: list[dict[str, Any]],
) -> tuple[int | None, dict[str, Any]]:
    if (
        not args.attention_causal_head_select
        or args.attention_intervention == "none"
        or heat_record is None
    ):
        return None, {}
    head_vectors = _attention_record_to_head_vectors(heat_record)
    if head_vectors is None:
        return None, {}

    candidate_heads = _candidate_attention_heads(
        head_vectors,
        head_stats_rows,
        args.attention_causal_top_k_heads,
    )
    rows_by_head = {
        int(row["head"]): row
        for row in head_stats_rows
        if row.get("head") is not None
    }
    best_head: int | None = None
    best_delta = float("-inf")
    best_summary: dict[str, Any] = {}

    for candidate_rank, head_index in enumerate(candidate_heads):
        values = head_vectors[head_index]
        high, low = _intervention_token_indices(
            values,
            args.attention_causal_token_fraction,
        )
        if not high:
            continue
        high_delta = _run_token_intervention(
            model,
            args,
            env_obs,
            baseline_action,
            heat_record,
            high,
        )
        low_delta: float | None = None
        ratio: float | None = None
        if args.attention_causal_include_low and low:
            low_delta = _run_token_intervention(
                model,
                args,
                env_obs,
                baseline_action,
                heat_record,
                low,
            )
            ratio = float(high_delta / (low_delta + 1e-8))

        row = rows_by_head.get(head_index)
        row_update: dict[str, Any] = {
            "causal_candidate_rank": candidate_rank,
            "causal_token_fraction": float(args.attention_causal_token_fraction),
            "causal_token_count": len(high),
            "delta_action_high_attention": high_delta,
            "delta_action_low_attention": low_delta,
            "intervention_ratio": ratio,
            "intervention_mode": args.attention_intervention,
        }
        if row is not None:
            row.update(row_update)

        if high_delta > best_delta:
            best_delta = high_delta
            best_head = head_index
            best_summary = {
                "intervention_head": int(head_index),
                "delta_action_high_attention": high_delta,
                "delta_action_low_attention": low_delta,
                "intervention_ratio": ratio,
                "intervention_token_count": len(high),
                "causal_candidate_rank": candidate_rank,
                "causal_head_candidate_count": len(candidate_heads),
            }

    for row in head_stats_rows:
        row["causal_selected_head"] = (
            best_head is not None and row.get("head") == best_head
        )
    return best_head, best_summary


def _add_path(path: Path) -> None:
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def _require_nonempty_dir(path: Path, description: str) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {description}: {path}")
    if not any(path.iterdir()):
        raise FileNotFoundError(f"Empty {description}: {path}")


def _resolve_demo_path(
    demo_path: str | None,
    demo_root: Path,
    passage: int,
    selection: str,
) -> Path:
    if demo_path:
        path = Path(demo_path).expanduser()
        _require_file(path, "KinDER Motion2D demo")
        return path

    env_dir = demo_root / f"Motion2D-p{passage}"
    _require_nonempty_dir(env_dir, f"Motion2D-p{passage} demo directory")
    candidates = sorted(p for p in env_dir.rglob("*.p") if p.is_file())
    if not candidates:
        raise FileNotFoundError(f"No Motion2D-p{passage} demos under {env_dir}")
    if selection == "latest":
        return max(candidates, key=lambda p: p.stat().st_mtime)
    if selection == "random":
        return random.SystemRandom().choice(candidates)
    return candidates[0]


def _load_demo(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        return pkl.load(f)


def _resize_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[:2] == (height, width):
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def _save_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), frames, fps=fps, codec="libx264")


def _env_truthy(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _decode_video_prediction(
    model: torch.nn.Module,
    video_pred: torch.Tensor,
) -> list[np.ndarray]:
    from einops import rearrange

    action_head = getattr(model, "action_head", None)
    if action_head is None or not hasattr(action_head, "vae"):
        raise RuntimeError("DreamZero policy has no action_head.vae for video decode")
    with torch.no_grad():
        frames = action_head.vae.decode(
            video_pred,
            tiled=action_head.tiled,
            tile_size=(action_head.tile_size_height, action_head.tile_size_width),
            tile_stride=(action_head.tile_stride_height, action_head.tile_stride_width),
        )
    frames = rearrange(frames, "b c t h w -> b t h w c")[0]
    frames = (
        ((frames.float() + 1) * 127.5)
        .clip(0, 255)
        .cpu()
        .numpy()
        .astype(np.uint8)
    )
    return list(frames)


def _load_safetensors_dir(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    index_path = path / "model.safetensors.index.json"
    single_path = path / "model.safetensors"
    state_dict: dict[str, torch.Tensor] = {}
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        for shard in sorted(set(index["weight_map"].values())):
            state_dict.update(load_file(str(path / shard)))
        return state_dict
    if single_path.is_file():
        return load_file(str(single_path))
    raise FileNotFoundError(f"No model.safetensors weights under {path}")


def _extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError(f"Expected checkpoint dict, got {type(checkpoint).__name__}")
    candidates = [
        ("fsdp_checkpoint", "model"),
        ("state_dict",),
        ("model_state_dict",),
        ("model",),
        ("module",),
    ]
    for path in candidates:
        current: Any = checkpoint
        for key in path:
            if not isinstance(current, dict) or key not in current:
                break
            current = current[key]
        else:
            if isinstance(current, dict) and any(
                torch.is_tensor(v) for v in current.values()
            ):
                return {k: v for k, v in current.items() if torch.is_tensor(v)}
    if any(torch.is_tensor(v) for v in checkpoint.values()):
        return {k: v for k, v in checkpoint.items() if torch.is_tensor(v)}
    raise KeyError(f"No tensor state_dict found in checkpoint keys={list(checkpoint)}")


def _load_raw_weights(path: Path) -> dict[str, torch.Tensor]:
    if path.is_dir():
        if (path / "model.safetensors").is_file() or (
            path / "model.safetensors.index.json"
        ).is_file():
            return _load_safetensors_dir(path)
        for rel in (
            "model_state_dict/full_weights.pt",
            "actor/model_state_dict/full_weights.pt",
            "model.pt",
            "full_weights.pt",
        ):
            candidate = path / rel
            if candidate.is_file():
                return _extract_state_dict(
                    torch.load(candidate, map_location="cpu", weights_only=False)
                )
        raise FileNotFoundError(f"No supported checkpoint weights under {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    return _extract_state_dict(torch.load(path, map_location="cpu", weights_only=False))


def _candidate_keys(name: str) -> list[str]:
    keys = [name]
    prefixes = (
        "_orig_mod.",
        "module.",
        "model.",
        "_fsdp_wrapped_module.",
    )
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            for key in list(keys):
                if key.startswith(prefix):
                    stripped = key[len(prefix) :]
                    if stripped not in keys:
                        keys.append(stripped)
                        changed = True
    return keys


def _load_policy_weights(model: torch.nn.Module, weights_path: Path) -> None:
    raw_state = _load_raw_weights(weights_path)
    target_state = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    for raw_key, value in raw_state.items():
        for key in _candidate_keys(raw_key):
            if key in target_state and tuple(target_state[key].shape) == tuple(value.shape):
                matched[key] = value
                break
    if not matched:
        sample = sorted(raw_state)[:20]
        raise RuntimeError(
            f"No checkpoint tensors matched policy state_dict. First raw keys: {sample}"
        )
    missing, unexpected = model.load_state_dict(matched, strict=False)
    print(
        "Loaded DreamZero policy weights: "
        f"matched={len(matched)} missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    if missing:
        print(f"First missing keys: {missing[:20]}", flush=True)
    if unexpected:
        print(f"First unexpected keys: {unexpected[:20]}", flush=True)


def _compose_model_cfg(args: argparse.Namespace):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    config_dir = Path(args.dreamzero_root) / "configs" / "rlinf"
    overrides = [
        f"actor.model.tokenizer_path={args.tokenizer_dir}",
        f"actor.model.diffusion_model_pretrained_path={args.wan22_ckpt_dir}",
        f"actor.model.text_encoder_pretrained_path={args.wan22_text_encoder_path}",
        f"actor.model.image_encoder_pretrained_path={args.image_encoder_path}",
        f"actor.model.vae_pretrained_path={args.wan22_vae_path}",
        f"actor.model.metadata_json_path={args.metadata_json}",
        f"actor.model.action_head_cfg.config.num_inference_timesteps={args.num_inference_steps}",
        "actor.model.action_head_cfg.config.use_gradient_checkpointing=false",
        "actor.model.load_to_device=false",
    ]
    if args.action_horizon > 0:
        overrides.extend(
            [
                f"actor.model.action_horizon={args.action_horizon}",
                f"actor.model.action_head_cfg.config.action_horizon={args.action_horizon}",
            ]
        )
    if args.num_action_per_block > 0:
        overrides.extend(
            [
                f"actor.model.num_action_per_block={args.num_action_per_block}",
                f"actor.model.action_head_cfg.config.diffusion_model_cfg.num_action_per_block={args.num_action_per_block}",
            ]
        )
    with initialize_config_dir(config_dir=str(config_dir), version_base="1.1"):
        cfg = compose(
            config_name=args.config_name,
            overrides=overrides,
        )
    return OmegaConf.create(OmegaConf.to_container(cfg.actor.model, resolve=True))


def _make_policy(args: argparse.Namespace):
    from rlinf.models.embodiment.dreamzero import get_model
    from rlinf.models.embodiment.dreamzero.dreamzero_config import (
        validate_dreamzero_sft_model_cfg,
    )

    model_cfg = validate_dreamzero_sft_model_cfg(_compose_model_cfg(args))
    model = get_model(model_cfg, torch_dtype=torch.bfloat16)
    _load_policy_weights(model, Path(args.model_weights).expanduser())
    model.eval()
    model.to("cuda")
    if hasattr(model, "action_head"):
        model.action_head.eval()
        model.action_head.num_inference_steps = int(args.num_inference_steps)
        model.action_head.num_inference_timesteps = int(args.num_inference_steps)
        if hasattr(model.action_head, "model"):
            model.action_head.model.gradient_checkpointing = False
            if hasattr(model.action_head.model, "fine_grained_gradient_checkpointing"):
                model.action_head.model.fine_grained_gradient_checkpointing = False
            if hasattr(model.action_head.model, "pre_fsdp_block_checkpointing"):
                model.action_head.model.pre_fsdp_block_checkpointing = False
    return model


def _history_array(history: list[np.ndarray], num_frames: int) -> np.ndarray:
    if not history:
        raise ValueError("empty frame history")
    frames = list(history[-num_frames:])
    if len(frames) < num_frames:
        frames = [frames[0]] * (num_frames - len(frames)) + frames
    return np.stack(frames, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rlinf-root", default=os.getenv("RLINF_ROOT", ""))
    parser.add_argument("--dreamzero-root", default=os.getenv("DREAMZERO_ROOT", ""))
    parser.add_argument("--config-name", default=os.getenv("RLINF_CONFIG_NAME", "kinder_motion2d_sft_dreamzero_5b_full_10eps"))
    parser.add_argument("--model-weights", default=os.getenv("MODEL_WEIGHTS_PATH", ""))
    parser.add_argument("--metadata-json", default=os.getenv("DREAMZERO_METADATA_JSON", ""))
    parser.add_argument("--kinder-root", default=os.getenv("KINDER_ROOT", "/home/robin_wang/kindergarden"))
    parser.add_argument("--demo-root", default=os.getenv("KINDER_DEMO_ROOT", "/home/robin_wang/kindergarden/demos"))
    parser.add_argument("--demo-path", default=os.getenv("KINDER_DEMO_PATH", ""))
    parser.add_argument("--demo-selection", choices=["first", "latest", "random"], default=os.getenv("KINDER_DEMO_SELECTION", "first"))
    parser.add_argument("--env-id", default=os.getenv("KINDER_ENV_ID", ""))
    parser.add_argument("--eval-seed", type=int, default=int(os.getenv("KINDER_EVAL_SEED")) if os.getenv("KINDER_EVAL_SEED") else None)
    parser.add_argument("--eval-passages", default=os.getenv("EVAL_PASSAGES", ""))
    parser.add_argument("--eval-seeds", default=os.getenv("EVAL_SEEDS", ""))
    parser.add_argument("--motion2d-passage", type=int, default=int(os.getenv("MOTION2D_PASSAGE", "0")))
    parser.add_argument("--prompt", default=os.getenv("KINDER_PROMPT", DEFAULT_PROMPT))
    parser.add_argument("--wan22-ckpt-dir", default=os.getenv("WAN22_CKPT_DIR", ""))
    parser.add_argument("--wan22-text-encoder-path", default=os.getenv("WAN22_TEXT_ENCODER_PATH", ""))
    parser.add_argument("--wan22-vae-path", default=os.getenv("WAN22_VAE_PATH", ""))
    parser.add_argument("--image-encoder-path", default=os.getenv("IMAGE_ENCODER_PATH", ""))
    parser.add_argument("--tokenizer-dir", default=os.getenv("TOKENIZER_DIR", ""))
    parser.add_argument("--output-dir", default=os.getenv("OUT_DIR", "./eval_outputs/kinder_motion2d_policy_rollout"))
    parser.add_argument("--image-height", type=int, default=int(os.getenv("IMAGE_HEIGHT", "160")))
    parser.add_argument("--image-width", type=int, default=int(os.getenv("IMAGE_WIDTH", "320")))
    parser.add_argument("--num-frames", type=int, default=int(os.getenv("NUM_CONTEXT_FRAMES", "9")))
    parser.add_argument("--num-inference-steps", type=int, default=int(os.getenv("NUM_INFERENCE_STEPS", "4")))
    parser.add_argument("--action-horizon", type=int, default=int(os.getenv("RLINF_ACTION_HORIZON", "0")))
    parser.add_argument("--num-action-per-block", type=int, default=int(os.getenv("RLINF_NUM_ACTION_PER_BLOCK", "0")))
    parser.add_argument("--max-env-steps", type=int, default=int(os.getenv("MAX_ENV_STEPS", "80")))
    parser.add_argument("--fps", type=int, default=int(os.getenv("OUTPUT_FPS", "10")))
    parser.add_argument("--save-composite-video", action="store_true", default=_parse_bool_env("SAVE_COMPOSITE_VIDEO", True))
    parser.add_argument("--save-prediction-videos", action="store_true", default=_env_truthy("SAVE_PREDICTION_VIDEOS"))
    parser.add_argument("--prediction-video-dir", default=os.getenv("PREDICTION_VIDEO_DIR", ""))
    parser.add_argument("--prediction-video-every", type=int, default=int(os.getenv("PREDICTION_VIDEO_EVERY", "1")))
    parser.add_argument("--attention-debug", action="store_true", default=_parse_bool_env("ATTENTION_DEBUG"))
    parser.add_argument("--attention-layers", default=os.getenv("ATTENTION_LAYERS", "first,mid,last"))
    parser.add_argument("--attention-denoise-steps", default=os.getenv("ATTENTION_DENOISE_STEPS", "early,mid,final"))
    parser.add_argument("--attention-action-mode", choices=["first", "mean", "all"], default=os.getenv("ATTENTION_ACTION_MODE", "first"))
    parser.add_argument("--attention-head-agg", choices=["mean", "none"], default=os.getenv("ATTENTION_HEAD_AGG", "mean"))
    parser.add_argument("--attention-head-select", choices=["mean", "lowest_entropy", "max_peak", "best_non_sink"], default=os.getenv("ATTENTION_HEAD_SELECT", "mean"))
    parser.add_argument("--attention-map-mode", choices=["raw", "sink_suppressed", "zscore"], default=os.getenv("ATTENTION_MAP_MODE", "raw"))
    parser.add_argument("--attention-drop-top-left-patches", type=int, default=int(os.getenv("ATTENTION_DROP_TOP_LEFT_PATCHES", "0")))
    parser.add_argument("--attention-temporal-mode", choices=["current", "last", "mean"], default=os.getenv("ATTENTION_TEMPORAL_MODE", "current"))
    parser.add_argument("--attention-intervention", choices=["none", "zero", "shuffle"], default=os.getenv("ATTENTION_INTERVENTION", "none"))
    parser.add_argument("--attention-causal-head-select", action="store_true", default=_parse_bool_env("ATTENTION_CAUSAL_HEAD_SELECT"))
    parser.add_argument("--attention-causal-top-k-heads", type=int, default=int(os.getenv("ATTENTION_CAUSAL_TOP_K_HEADS", "0")))
    parser.add_argument("--attention-causal-token-fraction", type=float, default=float(os.getenv("ATTENTION_CAUSAL_TOKEN_FRACTION", "0.1")))
    parser.add_argument("--attention-causal-include-low", action="store_true", default=_parse_bool_env("ATTENTION_CAUSAL_INCLUDE_LOW"))
    return parser.parse_args()


def _resolve_attention_layers(model: torch.nn.Module, selector: str) -> list[int]:
    blocks = getattr(getattr(getattr(model, "action_head", None), "model", None), "blocks", [])
    num_layers = len(blocks)
    if num_layers <= 0:
        return []
    result: list[int] = []
    for token in selector.replace(",", " ").split():
        if token == "first":
            result.append(0)
        elif token == "mid":
            result.append(num_layers // 2)
        elif token == "last":
            result.append(num_layers - 1)
        else:
            result.append(int(token))
    return sorted({idx for idx in result if 0 <= idx < num_layers})


def _resolve_denoise_indices(num_steps: int, selector: str) -> list[int]:
    result: list[int] = []
    for token in selector.replace(",", " ").split():
        if token == "early":
            result.append(0)
        elif token == "mid":
            result.append(num_steps // 2)
        elif token == "final":
            result.append(num_steps - 1)
        else:
            result.append(int(token))
    return sorted({idx for idx in result if 0 <= idx < num_steps})


def _configure_attention(
    model: torch.nn.Module,
    args: argparse.Namespace,
    collector: list[dict[str, Any]] | None,
    intervention: dict[str, Any] | None = None,
) -> tuple[list[int], list[int]]:
    layers = _resolve_attention_layers(model, args.attention_layers)
    denoise_indices = _resolve_denoise_indices(args.num_inference_steps, args.attention_denoise_steps)
    action_head = getattr(model, "action_head", None)
    if action_head is not None and hasattr(action_head, "configure_attention_debug"):
        action_head.configure_attention_debug(
            enabled=collector is not None or intervention is not None,
            collector=collector,
            selected_layers=layers,
            selected_denoise_indices=denoise_indices,
            action_mode=args.attention_action_mode,
            head_agg=args.attention_head_agg,
            intervention=intervention,
        )
    return layers, denoise_indices


def _episode_specs(args: argparse.Namespace, demo_root: Path) -> list[dict[str, Any]]:
    passages = _parse_int_list(args.eval_passages, [int(args.motion2d_passage)])
    seeds = _parse_int_list(
        args.eval_seeds,
        [int(args.eval_seed)] if args.eval_seed is not None else [],
    )
    if args.eval_passages:
        if not seeds:
            raise RuntimeError("--eval-seeds/EVAL_SEEDS is required with --eval-passages")
        return [
            {
                "env_id": f"kinder/Motion2D-p{passage}-v0",
                "eval_seed": seed,
                "demo_path": None,
                "demo_seed": None,
                "passage": passage,
            }
            for passage in passages
            for seed in seeds
        ]
    if args.env_id:
        if not seeds:
            raise RuntimeError("KINDER_EVAL_SEED/--eval-seed is required with KINDER_ENV_ID/--env-id")
        return [
            {
                "env_id": args.env_id,
                "eval_seed": seed,
                "demo_path": None,
                "demo_seed": None,
                "passage": None,
            }
            for seed in seeds
        ]

    specs: list[dict[str, Any]] = []
    for passage in passages:
        demo_path = _resolve_demo_path(
            args.demo_path or None,
            demo_root,
            passage,
            args.demo_selection,
        )
        demo = _load_demo(demo_path)
        demo_seed = int(demo["seed"])
        env_id = str(demo["env_id"])
        eval_seeds = seeds or [demo_seed]
        for seed in eval_seeds:
            specs.append(
                {
                    "env_id": env_id,
                    "eval_seed": int(seed),
                    "demo_path": demo_path,
                    "demo_seed": demo_seed,
                    "passage": passage,
                }
            )
    return specs


def _safe_attention_for_json(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    safe_records = []
    for record in records:
        safe = {k: v for k, v in record.items() if k != "attention"}
        attention = record.get("attention")
        if torch.is_tensor(attention):
            safe["attention_shape"] = list(attention.shape)
        safe_records.append(safe)
    return safe_records


def _annotate_attention_records(
    records: list[dict[str, Any]],
    image_height: int,
    image_width: int,
    temporal_mode: str,
) -> None:
    for record in records:
        frame_seqlen = int(record.get("frame_seqlen") or 0)
        if frame_seqlen <= 0:
            continue
        patch_h, patch_w = _grid_for_frame(image_height, image_width, frame_seqlen)
        num_video_tokens = int(record.get("num_video_tokens") or 0)
        record["patch_grid_h"] = patch_h
        record["patch_grid_w"] = patch_w
        record["num_video_frames"] = num_video_tokens // frame_seqlen
        record["attention_temporal_mode"] = temporal_mode
        record["token_mapping"] = (
            "video_token_index -> frame = index // frame_seqlen; "
            "within_frame = index % frame_seqlen; "
            "h = within_frame // patch_grid_w; "
            "w = within_frame % patch_grid_w"
        )


def _geometry_summary(geometry: dict[str, Any]) -> dict[str, Any]:
    return {
        "robot": geometry.get("robot"),
        "goal": geometry.get("goal"),
        "obstacle_count": len(geometry.get("obstacles", [])),
        "obstacles": geometry.get("obstacles", []),
    }


def _prediction_frames_or_empty(model: torch.nn.Module, result: dict[str, Any]) -> list[np.ndarray]:
    video_pred = result.get("video_pred")
    if video_pred is None:
        return []
    return _decode_video_prediction(model, video_pred)


def _render_attention_grid(
    base_frame: np.ndarray,
    records: list[dict[str, Any]],
    layers: list[int],
    denoise_labels: list[str],
    args: argparse.Namespace,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not records:
        return None, None
    layer_cells = []
    for layer in layers:
        record = _choose_attention_record(records, layer=layer, denoise_label="final")
        heatmap = _attention_record_to_heatmap(
            record,
            args.image_height,
            args.image_width,
            args.attention_temporal_mode,
            head_select=args.attention_head_select,
            map_mode=args.attention_map_mode,
            drop_top_left_patches=args.attention_drop_top_left_patches,
        ) if record is not None else None
        cell = _overlay_heatmap(base_frame, heatmap)
        layer_cells.append(_put_label(cell, f"layer {layer}"))
    denoise_cells = []
    final_layer = layers[-1] if layers else None
    for label in denoise_labels:
        record = _choose_attention_record(records, layer=final_layer, denoise_label=label)
        heatmap = _attention_record_to_heatmap(
            record,
            args.image_height,
            args.image_width,
            args.attention_temporal_mode,
            head_select=args.attention_head_select,
            map_mode=args.attention_map_mode,
            drop_top_left_patches=args.attention_drop_top_left_patches,
        ) if record is not None else None
        cell = _overlay_heatmap(base_frame, heatmap)
        denoise_cells.append(_put_label(cell, f"denoise {label}"))
    layer_grid = np.concatenate(layer_cells, axis=1) if layer_cells else None
    denoise_grid = np.concatenate(denoise_cells, axis=1) if denoise_cells else None
    return layer_grid, denoise_grid


def _run_intervention(
    model: torch.nn.Module,
    args: argparse.Namespace,
    env_obs: dict[str, Any],
    baseline_action: np.ndarray,
    heat_record: dict[str, Any] | None,
    head_index: int | None = None,
) -> dict[str, float]:
    if args.attention_intervention == "none" or heat_record is None:
        return {}
    head_vectors = _attention_record_to_head_vectors(heat_record)
    if head_vectors is None:
        return {}
    if head_index is not None:
        head_index = int(np.clip(head_index, 0, head_vectors.shape[0] - 1))
        values = head_vectors[head_index]
    else:
        values = head_vectors.mean(dim=0)
    if values.numel() < 2:
        return {}
    high, low = _intervention_token_indices(
        values,
        args.attention_causal_token_fraction,
    )
    deltas: dict[str, float] = {}
    for name, indices in (("high", high), ("low", low)):
        delta = _run_token_intervention(
            model,
            args,
            env_obs,
            baseline_action,
            heat_record,
            indices,
        )
        deltas[f"delta_action_{name}_attention"] = delta
        if head_index is not None:
            deltas["intervention_head"] = int(head_index)
    low_delta = deltas.get("delta_action_low_attention", 0.0)
    high_delta = deltas.get("delta_action_high_attention", 0.0)
    deltas["intervention_ratio"] = float(high_delta / (low_delta + 1e-8))
    deltas["intervention_token_count"] = len(high)
    return deltas


def _run_episode(
    args: argparse.Namespace,
    model: torch.nn.Module,
    kinder_module: Any,
    spec: dict[str, Any],
    root_out_dir: Path,
) -> dict[str, Any]:
    env_id = str(spec["env_id"])
    eval_seed = int(spec["eval_seed"])
    if "Motion2D" not in env_id:
        raise ValueError(f"Expected Motion2D demo, got {env_id!r}")
    env_slug = env_id.replace("/", "_").replace("-", "_")
    episode_name = f"p{spec.get('passage')}_seed_{eval_seed}" if spec.get("passage") is not None else f"{env_slug}_seed_{eval_seed}"
    out_dir = root_out_dir / episode_name if len(_parse_int_list(args.eval_passages, [])) or len(_parse_int_list(args.eval_seeds, [])) > 1 else root_out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    prediction_video_dir = (
        Path(args.prediction_video_dir).expanduser()
        if args.prediction_video_dir
        else out_dir / "prediction_videos"
    )
    if args.save_prediction_videos:
        prediction_video_dir.mkdir(parents=True, exist_ok=True)

    print(f"Eval episode: env={env_id} seed={eval_seed} passage={spec.get('passage')}", flush=True)
    env = kinder_module.make(env_id, render_mode="rgb_array", allow_state_access=True)
    frames: list[np.ndarray] = []
    composite_frames: list[np.ndarray] = []
    attention_frames: list[np.ndarray] = []
    prediction_attention_frames: list[np.ndarray] = []
    attention_by_layer_frames: list[np.ndarray] = []
    attention_by_denoise_frames: list[np.ndarray] = []
    prediction_video_paths: list[str] = []
    rewards: list[float] = []
    raw_actions: list[list[float]] = []
    actions: list[list[float]] = []
    attention_stats_rows: list[dict[str, Any]] = []
    head_stats_rows: list[dict[str, Any]] = []
    raw_attention_records: list[dict[str, Any]] = []
    step_records: list[dict[str, Any]] = []
    terminated = False
    truncated = False
    total_reward = 0.0
    selected_layers: list[int] = []
    selected_denoise: list[int] = []
    denoise_labels = ["early", "mid", "final"]

    try:
        env.reset(seed=eval_seed)
        state_env = env.unwrapped if hasattr(env, "unwrapped") else env
        frame = _resize_frame(env.render(), args.image_height, args.image_width)
        frames.append(frame)
        selected_layers = _resolve_attention_layers(model, args.attention_layers)
        selected_denoise = _resolve_denoise_indices(args.num_inference_steps, args.attention_denoise_steps)
        for step in range(int(args.max_env_steps)):
            state = np.asarray(state_env.get_state(), dtype=np.float32)[:9]
            history = _history_array(frames, args.num_frames)
            env_obs = {
                "main_images": history[None, ...],
                "states": state[None, :],
                "task_descriptions": [args.prompt],
            }
            _reset_action_head_runtime(model)
            attention_collector: list[dict[str, Any]] | None = [] if args.attention_debug else None
            _configure_attention(model, args, collector=attention_collector)
            pred_actions, result = model.predict_action_batch(
                env_obs,
                mode="eval",
                return_video_pred=bool(args.save_composite_video or args.save_prediction_videos or args.attention_debug),
                return_attention_debug=bool(args.attention_debug),
            )
            step_attention_records = list(attention_collector or [])
            _annotate_attention_records(
                step_attention_records,
                args.image_height,
                args.image_width,
                args.attention_temporal_mode,
            )
            raw_attention_records.extend(step_attention_records)
            pred_frames = _prediction_frames_or_empty(model, result)
            if (
                args.save_prediction_videos
                and pred_frames
                and args.prediction_video_every > 0
                and step % args.prediction_video_every == 0
            ):
                prediction_path = (
                    prediction_video_dir
                    / f"{env_slug}_seed{eval_seed}_step_{step:03d}_pred.mp4"
                )
                _save_video(prediction_path, pred_frames, fps=args.fps)
                prediction_video_paths.append(str(prediction_path))
            raw_action = np.asarray(pred_actions[0, 0], dtype=np.float32)
            action = raw_action.copy()
            if hasattr(env, "action_space") and hasattr(env.action_space, "low"):
                action = np.clip(action, env.action_space.low, env.action_space.high)

            geometry = _extract_geometry(env, frame)
            selected_record = _choose_attention_record(step_attention_records, denoise_label="final")
            step_head_stats, best_head = _attention_head_stats(
                selected_record,
                geometry,
                args.image_height,
                args.image_width,
                args.attention_temporal_mode,
                args.attention_drop_top_left_patches,
                episode_name,
                env_id,
                eval_seed,
                step,
            )
            causal_head, causal_summary = _run_causal_head_selection(
                model,
                args,
                env_obs,
                baseline_action=raw_action,
                heat_record=selected_record,
                head_stats_rows=step_head_stats,
            )
            if causal_head is not None:
                selected_head = causal_head
                selected_head_source = "causal_delta"
            elif args.attention_head_select == "best_non_sink":
                selected_head = best_head
                selected_head_source = "best_non_sink"
            else:
                selected_head = None
                selected_head_source = args.attention_head_select
            head_stats_rows.extend(step_head_stats)
            heatmap = _attention_record_to_heatmap(
                selected_record,
                args.image_height,
                args.image_width,
                args.attention_temporal_mode,
                head_select=args.attention_head_select,
                head_index=selected_head,
                map_mode=args.attention_map_mode,
                drop_top_left_patches=args.attention_drop_top_left_patches,
            ) if selected_record is not None else None
            stats = _attention_stats(heatmap, geometry)
            if stats:
                stats.update(
                    {
                        "episode": episode_name,
                        "env_id": env_id,
                        "seed": eval_seed,
                        "step": step,
                        "layer": selected_record.get("layer") if selected_record else None,
                        "denoise_index": selected_record.get("denoise_index") if selected_record else None,
                        "denoise_label": selected_record.get("denoise_label") if selected_record else None,
                        "selected_head": selected_head,
                        "selected_head_source": selected_head_source,
                        "attention_head_select": args.attention_head_select,
                        "attention_causal_head_select": bool(args.attention_causal_head_select),
                        "attention_causal_top_k_heads": int(args.attention_causal_top_k_heads),
                        "attention_causal_token_fraction": float(args.attention_causal_token_fraction),
                        "attention_map_mode": args.attention_map_mode,
                        "attention_drop_top_left_patches": args.attention_drop_top_left_patches,
                    }
                )
                if causal_summary:
                    stats.update(causal_summary)
                else:
                    stats.update(
                        _run_intervention(
                            model,
                            args,
                            env_obs,
                            baseline_action=raw_action,
                            heat_record=selected_record,
                            head_index=selected_head,
                        )
                    )
                attention_stats_rows.append(stats)
            _configure_attention(model, args, collector=None)

            _, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            rewards.append(float(reward))
            raw_actions.append(raw_action.astype(float).tolist())
            actions.append(action.astype(float).tolist())
            next_frame = _resize_frame(env.render(), args.image_height, args.image_width)
            frames.append(next_frame)

            if args.save_composite_video and pred_frames:
                for chunk_index, pred_frame in enumerate(pred_frames):
                    left = next_frame if chunk_index == len(pred_frames) - 1 else frame
                    composite_frames.append(_compose_side_by_side(left, pred_frame, step))
                    if args.attention_debug:
                        attention_overlay = _overlay_heatmap(left, heatmap)
                        attention_frames.append(_put_label(attention_overlay, f"attention step {step}"))
                        prediction_attention_frames.append(
                            _compose_side_by_side(left, _overlay_heatmap(pred_frame, heatmap), step)
                        )
                if args.attention_debug:
                    layer_grid, denoise_grid = _render_attention_grid(
                        frame,
                        step_attention_records,
                        selected_layers,
                        denoise_labels,
                        args,
                    )
                    if layer_grid is not None:
                        attention_by_layer_frames.append(layer_grid)
                    if denoise_grid is not None:
                        attention_by_denoise_frames.append(denoise_grid)
            selected_head_stats = (
                next(
                    (
                        row
                        for row in step_head_stats
                        if row.get("head") == selected_head
                    ),
                    None,
                )
                if selected_head is not None
                else None
            )
            step_records.append(
                {
                    "step": step,
                    "reward": float(reward),
                    "done": bool(terminated or truncated),
                    "raw_action": raw_action.astype(float).tolist(),
                    "action": action.astype(float).tolist(),
                    "geometry": _geometry_summary(geometry),
                    "selected_attention_head": selected_head,
                    "selected_attention_head_source": selected_head_source,
                    "selected_attention_head_stats": selected_head_stats,
                    "causal_attention_summary": causal_summary or None,
                    "attention_records": _safe_attention_for_json(step_attention_records),
                }
            )
            raw_suffix = ""
            if not np.allclose(raw_action, action):
                raw_suffix = f" raw_action={raw_action.tolist()}"
            print(
                f"step={step:03d} reward={float(reward):.4f} "
                f"done={terminated or truncated} action={action.tolist()}"
                f"{raw_suffix}",
                flush=True,
            )
            frame = next_frame
            if terminated or truncated:
                break
    finally:
        env.close()
        _configure_attention(model, args, collector=None)

    video_path = out_dir / "policy_rollout.mp4"
    _save_video(video_path, frames, fps=args.fps)
    composite_path = None
    if composite_frames:
        composite_path = out_dir / "trajectory_with_prediction.mp4"
        _save_video(composite_path, composite_frames, fps=args.fps)
    attention_video_path = None
    prediction_attention_path = None
    by_layer_path = None
    by_denoise_path = None
    raw_attention_path = None
    attention_stats_path = None
    head_stats_path = None
    if args.attention_debug:
        if attention_frames:
            attention_video_path = out_dir / "trajectory_with_attention.mp4"
            _save_video(attention_video_path, attention_frames, fps=args.fps)
        if prediction_attention_frames:
            prediction_attention_path = out_dir / "trajectory_prediction_attention.mp4"
            _save_video(prediction_attention_path, prediction_attention_frames, fps=args.fps)
        if attention_by_layer_frames:
            by_layer_path = out_dir / "attention_by_layer.mp4"
            _save_video(by_layer_path, attention_by_layer_frames, fps=max(1, min(args.fps, 4)))
        if attention_by_denoise_frames:
            by_denoise_path = out_dir / "attention_by_denoising_step.mp4"
            _save_video(by_denoise_path, attention_by_denoise_frames, fps=max(1, min(args.fps, 4)))
        raw_attention_path = out_dir / "raw_attention.pt"
        torch.save(raw_attention_records, raw_attention_path)
        attention_stats_path = out_dir / "attention_stats.csv"
        _write_csv(attention_stats_path, attention_stats_rows)
        head_stats_path = out_dir / "head_stats.csv"
        _write_csv(head_stats_path, head_stats_rows)

    manifest = {
        "demo_path": str(spec.get("demo_path")) if spec.get("demo_path") is not None else None,
        "env_id": env_id,
        "seed": eval_seed,
        "passage": spec.get("passage"),
        "demo_seed": spec.get("demo_seed"),
        "prompt": args.prompt,
        "model_weights": str(Path(args.model_weights).expanduser()),
        "policy_rollout_video": str(video_path),
        "trajectory_with_prediction_video": str(composite_path) if composite_path else None,
        "trajectory_with_attention_video": str(attention_video_path) if attention_video_path else None,
        "trajectory_prediction_attention_video": str(prediction_attention_path) if prediction_attention_path else None,
        "attention_by_layer_video": str(by_layer_path) if by_layer_path else None,
        "attention_by_denoising_step_video": str(by_denoise_path) if by_denoise_path else None,
        "raw_attention": str(raw_attention_path) if raw_attention_path else None,
        "attention_stats": str(attention_stats_path) if attention_stats_path else None,
        "head_stats": str(head_stats_path) if head_stats_path else None,
        "num_frames": len(frames),
        "num_steps": len(actions),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "success": bool(terminated),
        "total_reward": total_reward,
        "rewards": rewards,
        "raw_actions": raw_actions,
        "actions": actions,
        "image_height": args.image_height,
        "image_width": args.image_width,
        "num_context_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "selected_attention_layers": selected_layers,
        "selected_attention_denoise_indices": selected_denoise,
        "attention_action_mode": args.attention_action_mode,
        "attention_head_agg": args.attention_head_agg,
        "attention_head_select": args.attention_head_select,
        "attention_map_mode": args.attention_map_mode,
        "attention_drop_top_left_patches": args.attention_drop_top_left_patches,
        "attention_temporal_mode": args.attention_temporal_mode,
        "attention_intervention": args.attention_intervention,
        "attention_causal_head_select": bool(args.attention_causal_head_select),
        "attention_causal_top_k_heads": int(args.attention_causal_top_k_heads),
        "attention_causal_token_fraction": float(args.attention_causal_token_fraction),
        "attention_causal_include_low": bool(args.attention_causal_include_low),
        "save_prediction_videos": bool(args.save_prediction_videos),
        "prediction_videos": prediction_video_paths,
        "steps": step_records,
    }
    metadata_path = out_dir / "metadata.json"
    manifest_path = out_dir / f"{env_slug}_seed{eval_seed}_policy_rollout_manifest.json"
    metadata_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved policy rollout video: {video_path}", flush=True)
    if composite_path is not None:
        print(f"Saved composite prediction video: {composite_path}", flush=True)
    if attention_video_path is not None:
        print(f"Saved attention overlay video: {attention_video_path}", flush=True)
    print(f"Saved metadata: {metadata_path}", flush=True)
    return {
        "episode": episode_name,
        "env_id": env_id,
        "seed": eval_seed,
        "passage": spec.get("passage"),
        "num_steps": len(actions),
        "success": bool(terminated),
        "total_reward": total_reward,
        "policy_rollout_video": str(video_path),
        "trajectory_with_prediction_video": str(composite_path) if composite_path else "",
        "trajectory_with_attention_video": str(attention_video_path) if attention_video_path else "",
        "metadata": str(metadata_path),
    }


def main() -> None:
    args = parse_args()
    if not args.rlinf_root:
        raise RuntimeError("RLINF_ROOT is required")
    if not args.dreamzero_root:
        raise RuntimeError("DREAMZERO_ROOT is required")
    if not args.model_weights:
        raise RuntimeError("MODEL_WEIGHTS_PATH is required")
    if not torch.cuda.is_available():
        raise RuntimeError("DreamZero Motion2D rollout requires CUDA")

    rlinf_root = Path(args.rlinf_root).expanduser()
    dreamzero_root = Path(args.dreamzero_root).expanduser()
    kinder_root = Path(args.kinder_root).expanduser()
    demo_root = Path(args.demo_root).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    _add_path(rlinf_root)
    _add_path(dreamzero_root)
    _add_path(kinder_root / "src")
    _add_path(kinder_root)

    _require_nonempty_dir(kinder_root, "KINDER_ROOT")
    if not args.env_id and not args.eval_passages:
        _require_nonempty_dir(demo_root, "KINDER_DEMO_ROOT")
    _require_file(Path(args.metadata_json).expanduser(), "DreamZero metadata.json")
    _require_file(Path(args.wan22_text_encoder_path).expanduser(), "Wan2.2 text encoder")
    _require_file(Path(args.wan22_vae_path).expanduser(), "Wan2.2 VAE")
    _require_file(Path(args.image_encoder_path).expanduser(), "Wan2.1 image encoder")
    _require_nonempty_dir(Path(args.tokenizer_dir).expanduser(), "TOKENIZER_DIR")
    _require_nonempty_dir(Path(args.wan22_ckpt_dir).expanduser(), "WAN22_CKPT_DIR")

    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)

    import kinder

    kinder.register_all_environments()
    specs = _episode_specs(args, demo_root)
    print(f"Resolved {len(specs)} Motion2D eval episode(s)", flush=True)
    print(f"Prompt: {args.prompt}", flush=True)
    print(f"Model weights: {args.model_weights}", flush=True)
    print(f"Action horizon override: {args.action_horizon or '<config default>'}", flush=True)
    print(
        f"Num action per block override: {args.num_action_per_block or '<config default>'}",
        flush=True,
    )

    model = _make_policy(args)
    summary_rows = [_run_episode(args, model, kinder, spec, out_dir) for spec in specs]
    summary_path = out_dir / "eval_summary.csv"
    _write_csv(summary_path, summary_rows)
    print(f"Saved multi-episode eval summary: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
