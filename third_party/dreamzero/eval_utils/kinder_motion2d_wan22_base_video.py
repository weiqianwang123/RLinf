#!/usr/bin/env python3
"""Predict Motion2D video from raw Wan2.2 5B weights.

This is a small smoke test for the original Wan2.2-TI2V-5B backbone, not a
DreamZero/RLinf trained checkpoint. It replays one KinDER Motion2D demo,
selects a few rendered frames as visual context, then runs the Wan2.2 video
path with text/image conditioning only and saves the decoded prediction.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import dill as pkl
from einops import rearrange
import imageio
import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature


DEFAULT_PROMPT = (
    "A top-down 2D navigation scene. The round purple robot moves through the "
    "maze, avoids all black wall obstacles, and reaches the blue square goal on "
    "the right. Keep the same simple white background, black walls, purple "
    "circular robot, and blue square target. The robot should move smoothly and "
    "must not pass through obstacles."
)
DEFAULT_NEGATIVE_PROMPT = ""


def _add_kinder_to_path(kinder_root: Path) -> None:
    src = kinder_root / "src"
    for path in (src, kinder_root):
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
) -> Path:
    if demo_path:
        path = Path(demo_path).expanduser()
        _require_file(path, "KinDER Motion2D demo")
        return path

    env_dir = demo_root / f"Motion2D-p{passage}"
    _require_nonempty_dir(env_dir, f"Motion2D-p{passage} demo directory")
    candidates = [p for p in env_dir.rglob("*.p") if p.is_file()]
    if not candidates:
        raise FileNotFoundError(f"No Motion2D-p{passage} demos under {env_dir}")
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _load_demo(demo_path: Path) -> dict:
    with demo_path.open("rb") as f:
        return pkl.load(f)


def _resize_frame(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    if frame.shape[:2] == (height, width):
        return frame
    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_LINEAR)


def _replay_motion2d_demo(
    demo_path: Path,
    *,
    kinder_root: Path,
    image_height: int,
    image_width: int,
    max_replay_steps: int | None,
) -> tuple[list[np.ndarray], dict[str, object]]:
    _add_kinder_to_path(kinder_root)

    import kinder

    kinder.register_all_environments()
    demo = _load_demo(demo_path)
    env_id = str(demo["env_id"])
    if "Motion2D" not in env_id:
        raise ValueError(f"Expected a Motion2D demo, got env_id={env_id!r}")

    actions = list(demo["actions"])
    if max_replay_steps is not None:
        actions = actions[: int(max_replay_steps)]

    env = kinder.make(env_id, render_mode="rgb_array", allow_state_access=True)
    frames: list[np.ndarray] = []
    total_reward = 0.0
    terminated = False
    truncated = False
    try:
        env.reset(seed=int(demo["seed"]))
        frames.append(_resize_frame(env.render(), image_height, image_width))
        for action in actions:
            _, reward, terminated, truncated, _ = env.step(action)
            total_reward += float(reward)
            frames.append(_resize_frame(env.render(), image_height, image_width))
            if terminated or truncated:
                break
    finally:
        env.close()

    if len(frames) < 2:
        raise RuntimeError(f"Demo replay produced too few frames: {demo_path}")

    metadata = {
        "demo_path": str(demo_path),
        "env_id": env_id,
        "seed": int(demo["seed"]),
        "num_demo_actions": len(demo["actions"]),
        "num_replayed_frames": len(frames),
        "total_reward": total_reward,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }
    return frames, metadata


def _select_context_indices(
    num_frames: int,
    *,
    start_frame: int,
    init_frames: int,
    init_span: int,
) -> list[int]:
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    start = min(max(int(start_frame), 0), num_frames - 1)
    count = max(int(init_frames), 1)
    end = min(start + max(int(init_span), 0), num_frames - 1)
    if count == 1 or end <= start:
        return [start]
    indices = np.linspace(start, end, num=count)
    selected = sorted({int(round(i)) for i in indices})
    while len(selected) < count:
        selected.append(selected[-1])
    return selected[:count]


def _pad_context_frames(frames: np.ndarray, min_frames: int = 4) -> np.ndarray:
    if frames.shape[0] >= min_frames:
        return frames
    pad = np.repeat(frames[-1:], min_frames - frames.shape[0], axis=0)
    return np.concatenate([frames, pad], axis=0)


def _make_action_head(
    *,
    wan22_ckpt_dir: Path,
    image_encoder_dir: Path,
    tokenizer_dir: Path,
    image_height: int,
    image_width: int,
    num_inference_steps: int,
    cfg_scale: float,
    seed: int,
):
    from groot.vla.model.dreamzero.action_head.wan_flow_matching_action_tf import (
        WANPolicyHead,
        WANPolicyHeadConfig,
    )

    text_encoder_path = wan22_ckpt_dir / "models_t5_umt5-xxl-enc-bf16.pth"
    vae_path = wan22_ckpt_dir / "Wan2.2_VAE.pth"
    image_encoder_path = (
        image_encoder_dir / "models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
    )
    _require_file(text_encoder_path, "Wan2.2 text encoder")
    _require_file(vae_path, "Wan2.2 VAE")
    _require_file(image_encoder_path, "Wan2.1 CLIP image encoder")
    _require_file(
        wan22_ckpt_dir / "diffusion_pytorch_model.safetensors.index.json",
        "Wan2.2 DiT index",
    )

    config = WANPolicyHeadConfig(
        tiled=False,
        tile_size_height=34,
        tile_size_width=34,
        tile_stride_height=18,
        tile_stride_width=16,
        num_frames=33,
        num_frame_per_block=2,
        target_video_height=int(image_height),
        target_video_width=int(image_width),
        action_dim=32,
        action_horizon=24,
        max_action_dim=32,
        max_state_dim=64,
        hidden_size=64,
        input_embedding_dim=1536,
        backbone_embedding_dim=0,
        train_architecture="full",
        skip_component_loading=False,
        use_gradient_checkpointing=False,
        use_fine_grained_gradient_checkpointing=False,
        use_pre_fsdp_block_checkpointing=False,
        pre_fsdp_checkpoint_impl="REENTRANT",
        num_inference_timesteps=int(num_inference_steps),
        diffusion_model_cfg={
            "_target_": "groot.vla.model.dreamzero.modules.wan_video_dit_action_casual_chunk.CausalWanModel",
            "_convert_": "object",
            "diffusion_model_pretrained_path": str(wan22_ckpt_dir),
            "model_type": "ti2v",
            "frame_seqlen": 50,
            "dim": 3072,
            "in_dim": 48,
            "concat_first_frame_latent": False,
            "ffn_dim": 14336,
            "out_dim": 48,
            "freq_dim": 256,
            "eps": 1e-6,
            "num_heads": 24,
            "num_layers": 30,
            "max_chunk_size": 4,
            "num_frame_per_block": 2,
            "action_dim": 32,
            "num_action_per_block": 24,
            "num_state_per_block": 1,
            "max_state_dim": 64,
            "hidden_size": 64,
        },
        text_encoder_cfg={
            "_target_": "groot.vla.model.dreamzero.modules.wan_video_text_encoder.WanTextEncoder",
            "_convert_": "object",
            "text_encoder_pretrained_path": str(text_encoder_path),
        },
        image_encoder_cfg={
            "_target_": "groot.vla.model.dreamzero.modules.wan_video_image_encoder.WanImageEncoder",
            "_convert_": "object",
            "image_encoder_pretrained_path": str(image_encoder_path),
        },
        vae_cfg={
            "_target_": "groot.vla.model.dreamzero.modules.wan_video_vae.WanVideoVAE38",
            "_convert_": "object",
            "vae_pretrained_path": str(vae_path),
            "z_dim": 48,
            "dim": 160,
        },
        noise_beta_alpha=1.5,
        noise_beta_beta=1.0,
        noise_s=0.999,
        num_timestep_buckets=1000,
        decouple_video_action_noise=False,
        decouple_inference_noise=False,
        video_noise_beta_alpha=3.0,
        video_noise_beta_beta=1.0,
        video_inference_final_noise=0.8,
        use_high_noise_emphasis=False,
    )

    head = WANPolicyHead(config)
    head.eval()
    head.post_initialize()
    head.eval()
    head.num_inference_steps = int(num_inference_steps)
    head.num_inference_timesteps = int(num_inference_steps)
    head.cfg_scale = float(cfg_scale)
    head.seed = int(seed)
    head.model.gradient_checkpointing = False
    return head


def _tokenize_prompt(tokenizer_dir: Path, prompt: str, negative_prompt: str):
    from groot.vla.model.dreamzero.transform.dreamzero_cotrain import (
        HuggingfaceTokenizer,
    )

    tokenizer = HuggingfaceTokenizer(
        name=str(tokenizer_dir),
        seq_len=512,
        clean="whitespace",
        local_files_only=True,
    )
    input_ids, attention_mask = tokenizer(prompt, return_mask=True)
    neg_ids, neg_mask = tokenizer(negative_prompt, return_mask=True)
    return input_ids, attention_mask, neg_ids, neg_mask


def _make_batch(
    frames: np.ndarray,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    neg_ids: torch.Tensor,
    neg_mask: torch.Tensor,
) -> BatchFeature:
    device = torch.device("cuda")
    images = torch.from_numpy(frames.astype(np.uint8, copy=False)).unsqueeze(0).to(device)
    return BatchFeature(
        data={
            "images": images,
            "text": input_ids.to(device),
            "text_attention_mask": attention_mask.to(device),
            "text_negative": neg_ids.to(device),
            "text_attention_mask_negative": neg_mask.to(device),
        }
    )


def _prepare_videos(head, images: torch.Tensor) -> torch.Tensor:
    videos = rearrange(images, "b t h w c -> b c t h w")
    if videos.dtype == torch.uint8:
        videos = videos.float() / 255.0
        videos = videos.to(dtype=head.dtype)
        bsz, channels, steps, height, width = videos.shape
        videos = videos.permute(0, 2, 1, 3, 4).reshape(
            bsz * steps, channels, height, width
        )
        videos = head.normalize_video(videos)
        videos = videos.reshape(bsz, steps, channels, height, width).permute(
            0, 2, 1, 3, 4
        )
        videos = videos.to(dtype=head.dtype)

    target_h = getattr(head.config, "target_video_height", None)
    target_w = getattr(head.config, "target_video_width", None)
    if target_h is not None and target_w is not None:
        _, _, _, height, width = videos.shape
        if (height, width) != (int(target_h), int(target_w)):
            bsz, channels, steps, _, _ = videos.shape
            videos = torch.nn.functional.interpolate(
                videos.reshape(bsz * steps, channels, height, width),
                size=(int(target_h), int(target_w)),
                mode="bilinear",
                align_corners=False,
            ).reshape(bsz, channels, steps, int(target_h), int(target_w))
    return videos.to(dtype=torch.bfloat16)


def _align_dit_step_mask(head, num_timesteps: int) -> None:
    if getattr(head, "dynamic_cache_schedule", False):
        return
    mask = getattr(head, "dit_step_mask", None)
    if mask is not None and len(mask) == num_timesteps:
        return
    old_len = len(mask) if mask is not None else 0
    head.dit_step_mask = [True] * int(num_timesteps)
    print(
        "Adjusted Wan2.2 DiT step mask for video-only smoke: "
        f"{old_len} -> {num_timesteps} all-run steps",
        flush=True,
    )


@torch.no_grad()
def _wan22_video_only_step(
    head,
    action_input: BatchFeature,
    *,
    latent_video: torch.Tensor | None = None,
) -> torch.Tensor:
    head.set_frozen_modules_to_eval_mode()
    data = action_input
    videos = _prepare_videos(head, data["images"])

    if head.language is None:
        print("language is None, reset current_start_frame to 0", flush=True)
        head.language = data["text"]
        head.current_start_frame = 0
    elif not torch.equal(head.language, data["text"]):
        print("language changed, reset current_start_frame to 0", flush=True)
        head.current_start_frame = 0
        head.language = data["text"]
    elif videos.shape[2] == 1:
        print("single-frame input, reset current_start_frame to 0", flush=True)
        head.current_start_frame = 0
    elif head.current_start_frame >= head.model.local_attn_size:
        print("current_start_frame reached local cache window, reset", flush=True)
        head.current_start_frame = 0

    text_inputs = head._prepare_text_inputs(data)
    prompt_embs = [
        head.encode_prompt(text, attention_mask) for text, attention_mask in text_inputs
    ]

    _, _, _, height, width = videos.shape
    if videos.shape[2] in (4, 9):
        image = videos[:, :, -1:].transpose(1, 2)
    else:
        image = videos[:, :, :1].transpose(1, 2)

    if head.current_start_frame == 0:
        clip_feas, ys, image = head.encode_image(image, head.num_frames, height, width)
        head.clip_feas = clip_feas.to(dtype=image.dtype)
        head.ys = ys.to(dtype=image.dtype)

    if head.clip_feas is None or head.ys is None:
        raise RuntimeError("Wan2.2 CLIP features were not initialized")

    if latent_video is not None and head.current_start_frame != 0:
        image = latent_video
    elif head.current_start_frame != 0:
        if (videos.shape[2] - 1) // 4 == head.num_frame_per_block:
            pass
        elif videos.shape[2] // 4 != head.num_frame_per_block:
            repeat_factor = head.num_frame_per_block // max(videos.shape[2] // 4, 1)
            videos = torch.repeat_interleave(videos, repeat_factor, dim=2)
            first_frame = videos[:, :, 0:1]
            videos = torch.cat([first_frame, videos], dim=2)
        else:
            first_frame = videos[:, :, 0:1]
            videos = torch.cat([first_frame, videos], dim=2)

        image = head.encode_video(
            videos,
            tiled=head.tiled,
            tile_size=(head.tile_size_height, head.tile_size_width),
            tile_stride=(head.tile_stride_height, head.tile_stride_width),
        )

    noise_obs = head.generate_noise(
        (
            image.shape[0],
            image.shape[1],
            head.num_frame_per_block,
            image.shape[3],
            image.shape[4],
        ),
        seed=head.seed,
        device="cuda",
        dtype=torch.bfloat16,
    )
    batch_size, _, num_frames, latent_h, latent_w = noise_obs.shape
    frame_seqlen = (latent_h // 2) * (latent_w // 2)
    seq_len = num_frames * frame_seqlen

    image = image.transpose(1, 2)
    noise_obs = noise_obs.transpose(1, 2)

    if head.current_start_frame == 0:
        head.kv_cache1, head.kv_cache_neg = head._create_kv_caches(
            batch_size=batch_size,
            dtype=noise_obs.dtype,
            device=noise_obs.device,
            frame_seqlen=frame_seqlen,
        )
        head.crossattn_cache, head.crossattn_cache_neg = head._create_crossattn_caches(
            batch_size=batch_size,
            dtype=noise_obs.dtype,
            device=noise_obs.device,
        )

    kv_caches = head._get_caches([head.kv_cache1, head.kv_cache_neg])
    crossattn_caches = head._get_caches([head.crossattn_cache, head.crossattn_cache_neg])

    if head.current_start_frame == 0:
        timestep = torch.zeros(
            [batch_size, 1], device=noise_obs.device, dtype=torch.int64
        )
        head._run_diffusion_steps(
            noisy_input=image.transpose(1, 2),
            timestep=timestep,
            action=None,
            timestep_action=None,
            state=None,
            embodiment_id=None,
            context=prompt_embs,
            seq_len=frame_seqlen,
            y=head.ys[:, :, 0:1],
            clip_feature=head.clip_feas,
            kv_caches=kv_caches,
            crossattn_caches=crossattn_caches,
            kv_cache_metadata={"start_frame": 0, "update_kv_cache": True},
        )
        head.current_start_frame += 1

    timestep = torch.zeros(
        [batch_size, head.num_frame_per_block],
        device=noise_obs.device,
        dtype=torch.int64,
    )
    if head.current_start_frame != 1:
        current_ref_latents = image[:, -head.num_frame_per_block :]
        if head.current_start_frame <= head.ys.shape[2]:
            y = head.ys[
                :,
                :,
                head.current_start_frame
                - head.num_frame_per_block : head.current_start_frame,
            ]
        else:
            y = head.ys[:, :, -head.num_frame_per_block :]
        head._run_diffusion_steps(
            noisy_input=current_ref_latents.transpose(1, 2),
            timestep=timestep,
            action=None,
            timestep_action=None,
            state=None,
            embodiment_id=None,
            context=prompt_embs,
            seq_len=seq_len,
            y=y,
            clip_feature=head.clip_feas,
            kv_caches=kv_caches,
            crossattn_caches=crossattn_caches,
            kv_cache_metadata={
                "start_frame": head.current_start_frame - head.num_frame_per_block,
                "update_kv_cache": True,
            },
        )

    noisy_input = noise_obs
    from groot.vla.model.dreamzero.modules.flow_unipc_multistep_scheduler import (
        FlowUniPCMultistepScheduler,
    )

    sample_scheduler = FlowUniPCMultistepScheduler(
        num_train_timesteps=head.scheduler.num_train_timesteps,
        shift=1,
        use_dynamic_shifting=False,
    )
    sample_scheduler.set_timesteps(
        head.num_inference_steps,
        device=noise_obs.device,
        shift=head.sigma_shift,
    )
    _align_dit_step_mask(head, len(sample_scheduler.timesteps))

    prev_predictions = []
    head.skip_countdown = 0
    dit_compute_steps = 0
    for index, current_timestep in enumerate(sample_scheduler.timesteps):
        timestep = torch.ones(
            [batch_size, head.num_frame_per_block],
            device=noise_obs.device,
            dtype=torch.int64,
        ) * current_timestep

        should_run_model = head.should_run_model(index, current_timestep, prev_predictions)
        if should_run_model:
            dit_compute_steps += 1
            if head.current_start_frame + head.num_frame_per_block <= head.ys.shape[2]:
                y = head.ys[
                    :,
                    :,
                    head.current_start_frame : head.current_start_frame
                    + head.num_frame_per_block,
                ]
            else:
                y = head.ys[:, :, -head.num_frame_per_block :]

            predictions = head._run_diffusion_steps(
                noisy_input=noisy_input.transpose(1, 2),
                timestep=timestep,
                action=None,
                timestep_action=None,
                state=None,
                embodiment_id=None,
                context=prompt_embs,
                seq_len=seq_len,
                y=y,
                clip_feature=head.clip_feas,
                kv_caches=kv_caches,
                crossattn_caches=crossattn_caches,
                kv_cache_metadata={
                    "start_frame": head.current_start_frame,
                    "update_kv_cache": False,
                },
            )
            flow_pred_cond = predictions[0][0]
            if len(predictions) > 1:
                flow_pred_uncond = predictions[1][0]
                flow_pred = flow_pred_uncond + head.cfg_scale * (
                    flow_pred_cond - flow_pred_uncond
                )
            else:
                flow_pred = flow_pred_cond
            prev_predictions.append((current_timestep, flow_pred))
            if len(prev_predictions) > 2:
                prev_predictions.pop(0)
        else:
            if not prev_predictions:
                raise RuntimeError("No previous Wan2.2 prediction to reuse")
            _, flow_pred = prev_predictions[-1]

        noisy_input = sample_scheduler.step(
            model_output=flow_pred.transpose(1, 2),
            timestep=current_timestep,
            sample=noisy_input,
            step_index=index,
            return_dict=False,
        )[0]

    latents = noisy_input
    output = latents
    if head.current_start_frame == 1:
        output = torch.cat([image, output], dim=1)
    head.current_start_frame += head.num_frame_per_block
    torch.cuda.synchronize()
    print(
        "Wan2.2 video-only chunk generated: "
        f"latent_shape={tuple(output.transpose(1, 2).shape)}, "
        f"dit_compute_steps={dit_compute_steps}",
        flush=True,
    )
    return output.transpose(1, 2)


def _decode_latents_to_frames(head, latents: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        frames = head.vae.decode(
            latents,
            tiled=head.tiled,
            tile_size=(head.tile_size_height, head.tile_size_width),
            tile_stride=(head.tile_stride_height, head.tile_stride_width),
        )
    frames = rearrange(frames, "b c t h w -> b t h w c")[0]
    return ((frames.float() + 1) * 127.5).clip(0, 255).cpu().numpy().astype(np.uint8)


def _make_vae_roundtrip_input(frames: np.ndarray) -> tuple[np.ndarray, int]:
    if frames.shape[0] <= 0:
        raise ValueError("VAE round-trip requires at least one frame")
    vae_frames = np.concatenate([frames[:1], frames], axis=0)
    while (vae_frames.shape[0] - 1) % 4 != 0:
        vae_frames = np.concatenate([vae_frames, vae_frames[-1:]], axis=0)
    return vae_frames, 1


@torch.no_grad()
def _reconstruct_frames_with_vae(head, frames: np.ndarray) -> np.ndarray:
    vae_frames, drop_prefix = _make_vae_roundtrip_input(frames)
    images = torch.from_numpy(vae_frames.astype(np.uint8, copy=False)).unsqueeze(0)
    videos = _prepare_videos(head, images.to("cuda"))
    latents = head.encode_video(
        videos,
        tiled=head.tiled,
        tile_size=(head.tile_size_height, head.tile_size_width),
        tile_stride=(head.tile_stride_height, head.tile_stride_width),
    )
    recon_frames = _decode_latents_to_frames(head, latents)
    recon_frames = recon_frames[drop_prefix : drop_prefix + frames.shape[0]]
    if recon_frames.shape[0] != frames.shape[0]:
        raise RuntimeError(
            "Unexpected Wan VAE reconstruction length: "
            f"got {recon_frames.shape[0]}, expected {frames.shape[0]}"
        )
    return recon_frames


def _save_video(path: Path, frames: np.ndarray, fps: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), list(frames), fps=fps, codec="libx264")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kinder-root", default=os.getenv("KINDER_ROOT", "/home/robin_wang/kindergarden"))
    parser.add_argument("--demo-root", default=os.getenv("KINDER_DEMO_ROOT", "/home/robin_wang/kindergarden/demos"))
    parser.add_argument("--demo-path", default=os.getenv("KINDER_DEMO_PATH", ""))
    parser.add_argument("--motion2d-passage", type=int, default=int(os.getenv("MOTION2D_PASSAGE", "2")))
    parser.add_argument("--wan22-ckpt-dir", default=os.getenv("WAN22_CKPT_DIR", ""))
    parser.add_argument("--image-encoder-dir", default=os.getenv("IMAGE_ENCODER_DIR", ""))
    parser.add_argument("--tokenizer-dir", default=os.getenv("TOKENIZER_DIR", ""))
    parser.add_argument("--output-dir", default=os.getenv("OUT_DIR", "./eval_outputs/kinder_motion2d_wan22_base"))
    parser.add_argument("--prompt", default=os.getenv("KINDER_PROMPT", DEFAULT_PROMPT))
    parser.add_argument("--negative-prompt", default=os.getenv("KINDER_NEGATIVE_PROMPT", DEFAULT_NEGATIVE_PROMPT))
    parser.add_argument("--image-height", type=int, default=int(os.getenv("IMAGE_HEIGHT", "160")))
    parser.add_argument("--image-width", type=int, default=int(os.getenv("IMAGE_WIDTH", "320")))
    parser.add_argument("--start-frame", type=int, default=int(os.getenv("START_FRAME", "0")))
    parser.add_argument("--init-frames", type=int, default=int(os.getenv("INIT_FRAMES", "4")))
    parser.add_argument("--init-span", type=int, default=int(os.getenv("INIT_SPAN", "24")))
    parser.add_argument("--num-prediction-chunks", type=int, default=int(os.getenv("NUM_PREDICTION_CHUNKS", "1")))
    parser.add_argument("--num-inference-steps", type=int, default=int(os.getenv("NUM_INFERENCE_STEPS", "20")))
    parser.add_argument("--cfg-scale", type=float, default=float(os.getenv("CFG_SCALE", "3.0")))
    parser.add_argument("--seed", type=int, default=int(os.getenv("WAN_SEED", "1140")))
    parser.add_argument("--fps", type=int, default=int(os.getenv("OUTPUT_FPS", "5")))
    parser.add_argument("--max-replay-steps", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("DREAMZERO_DISABLE_TORCH_COMPILE", "1")
    os.environ.setdefault("NUM_DIT_STEPS", "16")

    if not torch.cuda.is_available():
        raise RuntimeError("Wan2.2 5B video prediction requires CUDA")
    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)

    kinder_root = Path(args.kinder_root).expanduser()
    demo_root = Path(args.demo_root).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    wan22_ckpt_dir = Path(args.wan22_ckpt_dir).expanduser()
    image_encoder_dir = Path(args.image_encoder_dir).expanduser()
    tokenizer_dir = Path(args.tokenizer_dir).expanduser()

    _require_nonempty_dir(kinder_root, "KINDER_ROOT")
    _require_nonempty_dir(demo_root, "KINDER_DEMO_ROOT")
    _require_nonempty_dir(wan22_ckpt_dir, "WAN22_CKPT_DIR")
    _require_nonempty_dir(image_encoder_dir, "IMAGE_ENCODER_DIR")
    _require_nonempty_dir(tokenizer_dir, "TOKENIZER_DIR")

    demo_path = _resolve_demo_path(
        args.demo_path or None,
        demo_root,
        args.motion2d_passage,
    )
    frames, metadata = _replay_motion2d_demo(
        demo_path,
        kinder_root=kinder_root,
        image_height=args.image_height,
        image_width=args.image_width,
        max_replay_steps=args.max_replay_steps,
    )
    context_indices = _select_context_indices(
        len(frames),
        start_frame=args.start_frame,
        init_frames=args.init_frames,
        init_span=args.init_span,
    )
    context_frames = np.stack([frames[i] for i in context_indices], axis=0)
    model_context_frames = _pad_context_frames(context_frames, min_frames=4)

    print("Motion2D demo:", demo_path, flush=True)
    print("Prompt:", args.prompt, flush=True)
    print("Context frame indices:", context_indices, flush=True)
    print(
        f"Using original Wan2.2 5B weights from {wan22_ckpt_dir}; "
        "no RLinf/SFT checkpoint is loaded.",
        flush=True,
    )

    head = _make_action_head(
        wan22_ckpt_dir=wan22_ckpt_dir,
        image_encoder_dir=image_encoder_dir,
        tokenizer_dir=tokenizer_dir,
        image_height=args.image_height,
        image_width=args.image_width,
        num_inference_steps=args.num_inference_steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
    )
    input_ids, attention_mask, neg_ids, neg_mask = _tokenize_prompt(
        tokenizer_dir,
        args.prompt,
        args.negative_prompt,
    )
    context_vae_recon_frames = _reconstruct_frames_with_vae(head, context_frames)

    pred_latents: list[torch.Tensor] = []

    first_batch = _make_batch(
        context_frames[:1],
        input_ids=input_ids,
        attention_mask=attention_mask,
        neg_ids=neg_ids,
        neg_mask=neg_mask,
    )
    first_latents = _wan22_video_only_step(head, first_batch)
    latent_context = first_latents[:, :, -head.num_frame_per_block :]

    if len(context_frames) > 1:
        context_batch = _make_batch(
            model_context_frames,
            input_ids=input_ids,
            attention_mask=attention_mask,
            neg_ids=neg_ids,
            neg_mask=neg_mask,
        )
        context_pred = _wan22_video_only_step(head, context_batch)
        pred_latents.append(context_pred)
        latent_context = context_pred[:, :, -head.num_frame_per_block :]
    else:
        pred_latents.append(first_latents)
        context_batch = first_batch

    for chunk_idx in range(max(int(args.num_prediction_chunks) - 1, 0)):
        print(f"Generating continuation chunk {chunk_idx + 1}", flush=True)
        pred = _wan22_video_only_step(
            head,
            context_batch,
            latent_video=latent_context,
        )
        pred_latents.append(pred)
        latent_context = pred[:, :, -head.num_frame_per_block :]

    all_latents = torch.cat(pred_latents, dim=2)
    pred_frames = _decode_latents_to_frames(head, all_latents)

    env_slug = str(metadata["env_id"]).replace("/", "_").replace("-", "_")
    seed = metadata["seed"]
    context_path = out_dir / f"{env_slug}_seed{seed}_context_{args.image_height}x{args.image_width}.mp4"
    context_vae_recon_path = out_dir / f"{env_slug}_seed{seed}_context_vae_recon_{args.image_height}x{args.image_width}.mp4"
    pred_path = out_dir / f"{env_slug}_seed{seed}_wan22_base_pred_{args.image_height}x{args.image_width}.mp4"
    manifest_path = out_dir / f"{env_slug}_seed{seed}_wan22_base_manifest.json"

    _save_video(context_path, context_frames, fps=args.fps)
    _save_video(context_vae_recon_path, context_vae_recon_frames, fps=args.fps)
    _save_video(pred_path, pred_frames, fps=args.fps)

    manifest = {
        **metadata,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "context_indices": context_indices,
        "context_video": str(context_path),
        "context_vae_reconstruction_video": str(context_vae_recon_path),
        "prediction_video": str(pred_path),
        "prediction_frames": int(pred_frames.shape[0]),
        "context_vae_reconstruction_frames": int(context_vae_recon_frames.shape[0]),
        "image_height": args.image_height,
        "image_width": args.image_width,
        "num_inference_steps": args.num_inference_steps,
        "cfg_scale": args.cfg_scale,
        "num_prediction_chunks": args.num_prediction_chunks,
        "wan22_ckpt_dir": str(wan22_ckpt_dir),
        "image_encoder_dir": str(image_encoder_dir),
        "tokenizer_dir": str(tokenizer_dir),
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved Motion2D context video: {context_path}", flush=True)
    print(f"Saved Wan VAE context reconstruction video: {context_vae_recon_path}", flush=True)
    print(f"Saved original Wan2.2 5B prediction video: {pred_path}", flush=True)
    print(f"Saved manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
