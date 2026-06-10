#!/usr/bin/env python3
"""Run one KinDER Motion2D episode with an RLinf DreamZero checkpoint."""

from __future__ import annotations

import argparse
import json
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
    parser.add_argument("--save-prediction-videos", action="store_true", default=_env_truthy("SAVE_PREDICTION_VIDEOS"))
    parser.add_argument("--prediction-video-dir", default=os.getenv("PREDICTION_VIDEO_DIR", ""))
    parser.add_argument("--prediction-video-every", type=int, default=int(os.getenv("PREDICTION_VIDEO_EVERY", "1")))
    return parser.parse_args()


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
    if not args.env_id:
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
    demo_path = None
    demo_seed = None
    if args.env_id:
        env_id = args.env_id
        if args.eval_seed is None:
            raise RuntimeError("KINDER_EVAL_SEED/--eval-seed is required with KINDER_ENV_ID/--env-id")
    else:
        demo_path = _resolve_demo_path(
            args.demo_path or None,
            demo_root,
            args.motion2d_passage,
            args.demo_selection,
        )
        demo = _load_demo(demo_path)
        env_id = str(demo["env_id"])
        demo_seed = int(demo["seed"])
    eval_seed = int(args.eval_seed if args.eval_seed is not None else demo_seed)
    if "Motion2D" not in env_id:
        raise ValueError(f"Expected Motion2D demo, got {env_id!r}")

    print(f"Eval demo: {demo_path if demo_path is not None else '<env-seed>'}", flush=True)
    print(f"Env id: {env_id}", flush=True)
    print(f"Eval seed: {eval_seed}", flush=True)
    print(f"Prompt: {args.prompt}", flush=True)
    print(f"Model weights: {args.model_weights}", flush=True)
    print(f"Action horizon override: {args.action_horizon or '<config default>'}", flush=True)
    print(
        f"Num action per block override: {args.num_action_per_block or '<config default>'}",
        flush=True,
    )

    model = _make_policy(args)
    env = kinder.make(env_id, render_mode="rgb_array", allow_state_access=True)
    env_slug = env_id.replace("/", "_").replace("-", "_")
    prediction_video_dir = (
        Path(args.prediction_video_dir).expanduser()
        if args.prediction_video_dir
        else out_dir / "prediction_videos"
    )
    prediction_video_paths: list[str] = []
    if args.save_prediction_videos:
        prediction_video_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving per-step prediction videos to: {prediction_video_dir}", flush=True)
    frames: list[np.ndarray] = []
    rewards: list[float] = []
    raw_actions: list[list[float]] = []
    actions: list[list[float]] = []
    terminated = False
    truncated = False
    total_reward = 0.0

    try:
        env.reset(seed=eval_seed)
        state_env = env.unwrapped if hasattr(env, "unwrapped") else env
        frame = _resize_frame(env.render(), args.image_height, args.image_width)
        frames.append(frame)
        for step in range(int(args.max_env_steps)):
            state = np.asarray(state_env.get_state(), dtype=np.float32)[:9]
            history = _history_array(frames, args.num_frames)
            env_obs = {
                "main_images": history[None, ...],
                "states": state[None, :],
                "task_descriptions": [args.prompt],
            }
            if hasattr(model, "action_head"):
                model.action_head.language = None
                model.action_head.current_start_frame = 0
            pred_actions, result = model.predict_action_batch(
                env_obs,
                mode="eval",
                return_video_pred=args.save_prediction_videos,
            )
            if (
                args.save_prediction_videos
                and args.prediction_video_every > 0
                and step % args.prediction_video_every == 0
            ):
                video_pred = result.get("video_pred")
                if video_pred is None:
                    print(
                        f"step={step:03d} has no video_pred in policy result",
                        flush=True,
                    )
                else:
                    prediction_path = (
                        prediction_video_dir
                        / f"{env_slug}_seed{eval_seed}_step_{step:03d}_pred.mp4"
                    )
                    pred_frames = _decode_video_prediction(model, video_pred)
                    _save_video(prediction_path, pred_frames, fps=args.fps)
                    prediction_video_paths.append(str(prediction_path))
                    print(f"Saved step prediction video: {prediction_path}", flush=True)
            raw_action = np.asarray(pred_actions[0, 0], dtype=np.float32)
            action = raw_action.copy()
            if hasattr(env, "action_space") and hasattr(env.action_space, "low"):
                action = np.clip(action, env.action_space.low, env.action_space.high)
            _, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            rewards.append(float(reward))
            raw_actions.append(raw_action.astype(float).tolist())
            actions.append(action.astype(float).tolist())
            frame = _resize_frame(env.render(), args.image_height, args.image_width)
            frames.append(frame)
            raw_suffix = ""
            if not np.allclose(raw_action, action):
                raw_suffix = f" raw_action={raw_action.tolist()}"
            print(
                f"step={step:03d} reward={float(reward):.4f} "
                f"done={terminated or truncated} action={action.tolist()}"
                f"{raw_suffix}",
                flush=True,
            )
            if terminated or truncated:
                break
    finally:
        env.close()

    out_dir.mkdir(parents=True, exist_ok=True)
    video_path = out_dir / f"{env_slug}_seed{eval_seed}_policy_rollout.mp4"
    manifest_path = out_dir / f"{env_slug}_seed{eval_seed}_policy_rollout_manifest.json"
    _save_video(video_path, frames, fps=args.fps)
    manifest = {
        "demo_path": str(demo_path) if demo_path is not None else None,
        "env_id": env_id,
        "seed": eval_seed,
        "demo_seed": demo_seed,
        "prompt": args.prompt,
        "model_weights": str(Path(args.model_weights).expanduser()),
        "video": str(video_path),
        "num_frames": len(frames),
        "num_steps": len(actions),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
        "total_reward": total_reward,
        "rewards": rewards,
        "raw_actions": raw_actions,
        "actions": actions,
        "action_space_low": (
            env.action_space.low.astype(float).tolist()
            if hasattr(env, "action_space") and hasattr(env.action_space, "low")
            else None
        ),
        "action_space_high": (
            env.action_space.high.astype(float).tolist()
            if hasattr(env, "action_space") and hasattr(env.action_space, "high")
            else None
        ),
        "image_height": args.image_height,
        "image_width": args.image_width,
        "num_context_frames": args.num_frames,
        "num_inference_steps": args.num_inference_steps,
        "action_horizon": args.action_horizon or None,
        "num_action_per_block": args.num_action_per_block or None,
        "save_prediction_videos": bool(args.save_prediction_videos),
        "prediction_video_every": int(args.prediction_video_every),
        "prediction_video_dir": str(prediction_video_dir),
        "prediction_videos": prediction_video_paths,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved policy rollout video: {video_path}", flush=True)
    print(f"Saved manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
