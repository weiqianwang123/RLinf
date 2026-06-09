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

"""DreamZero transform for KinDER Motion2D single-view demonstrations."""

from typing import Any

import numpy as np
from groot.vla.data.dataset.lerobot import ModalityConfig
from groot.vla.data.transform.base import ComposedModalityTransform
from groot.vla.data.transform.concat import ConcatTransform
from groot.vla.data.transform.state_action import (
    StateActionToTensor,
    StateActionTransform,
)
from groot.vla.data.transform.video import (
    VideoColorJitter,
    VideoResize,
    VideoToNumpy,
    VideoToTensor,
)

from rlinf.data.datasets.dreamzero.data_transforms.base import RolloutObsLayout
from rlinf.data.datasets.dreamzero.data_transforms.dream_transform import DreamTransform

_VIDEO_KEYS = ["video.image"]
_STATE_KEYS = ["state.state"]
_ACTION_KEYS = ["action.actions"]

_VIDEO_BACKEND = "torchvision"
_DEFAULT_VIDEO_HEIGHT = 160
_DEFAULT_VIDEO_WIDTH = 320
_NUM_VIDEO_FRAMES = 9
_DEFAULT_INSTRUCTION = "Move the robot into the target region while avoiding obstacles."


class KinderMotion2DDataTransform:
    """Single-camera KinDER Motion2D transform for RLinf DreamZero SFT."""

    TAG = "kinder_motion2d"
    DEFAULT_TAG_MAPPING = {"kinder_motion2d": 22}
    DEFAULT_ACTION_HORIZON = 16
    ROLLOUT_OBS_LAYOUT = RolloutObsLayout(
        video_fields=(("main_images", "video.image"),),
        state_fields=(("states", "state.state"),),
    )

    @staticmethod
    def format_training_prompt(instruction: str) -> str:
        """Use the task text directly for single-view Motion2D."""
        return instruction

    @staticmethod
    def concat_multiview_video(images: np.ndarray) -> np.ndarray:
        """Return the single Motion2D view unchanged."""
        if images.shape[0] != 1:
            raise ValueError(
                "kinder_motion2d expects exactly one video view, "
                f"got shape {images.shape}"
            )
        return images

    @staticmethod
    def get_modality_config() -> dict[str, ModalityConfig]:
        """Return modality config: 9 video frames and 16 actions."""
        return {
            "video": ModalityConfig(
                delta_indices=list(range(_NUM_VIDEO_FRAMES)),
                eval_delta_indices=[0],
                modality_keys=list(_VIDEO_KEYS),
            ),
            "state": ModalityConfig(
                delta_indices=[0],
                modality_keys=list(_STATE_KEYS),
            ),
            "action": ModalityConfig(
                delta_indices=list(
                    range(KinderMotion2DDataTransform.DEFAULT_ACTION_HORIZON)
                ),
                modality_keys=list(_ACTION_KEYS),
            ),
            "language": ModalityConfig(
                delta_indices=[0],
                modality_keys=["annotation.task"],
            ),
            "lapa_action": ModalityConfig(
                delta_indices=[0],
                modality_keys=["lapa_action"],
            ),
        }

    @staticmethod
    def get_transform(
        *,
        tokenizer_path: str,
        cfg: Any,
        embodiment_tag_mapping: dict[str, int],
    ) -> ComposedModalityTransform:
        """Build the full ``ComposedModalityTransform`` chain."""
        return KinderMotion2DDataTransform._build_composed_transform(
            tokenizer_path=tokenizer_path,
            state_horizon=int(cfg.get("state_horizon", 1)),
            action_horizon=int(
                cfg.get(
                    "action_horizon",
                    KinderMotion2DDataTransform.DEFAULT_ACTION_HORIZON,
                )
            ),
            max_state_dim=int(cfg.get("max_state_dim", 64)),
            max_action_dim=int(cfg.get("max_action_dim", 32)),
            max_length=int(cfg.get("max_seq_len", 512)),
            default_instruction=str(
                cfg.get("default_instruction", _DEFAULT_INSTRUCTION)
            ),
            language_dropout_prob=float(cfg.get("language_dropout_prob", 0.0)),
            always_use_default_instruction=bool(
                cfg.get("always_use_default_instruction", False)
            ),
            embodiment_tag_mapping=dict(embodiment_tag_mapping),
            video_height=int(cfg.get("target_video_height", _DEFAULT_VIDEO_HEIGHT)),
            video_width=int(cfg.get("target_video_width", _DEFAULT_VIDEO_WIDTH)),
            use_color_jitter=bool(cfg.get("use_video_color_jitter", False)),
        )

    @staticmethod
    def _build_composed_transform(
        tokenizer_path: str,
        state_horizon: int,
        action_horizon: int,
        max_state_dim: int,
        max_action_dim: int,
        max_length: int,
        default_instruction: str,
        language_dropout_prob: float,
        always_use_default_instruction: bool,
        embodiment_tag_mapping: dict[str, int],
        video_height: int,
        video_width: int,
        use_color_jitter: bool,
    ) -> ComposedModalityTransform:
        vk = list(_VIDEO_KEYS)
        state_k = list(_STATE_KEYS)
        action_k = list(_ACTION_KEYS)

        transforms: list[Any] = [
            VideoToTensor(apply_to=vk, backend=_VIDEO_BACKEND),
            VideoResize(
                apply_to=vk,
                backend=_VIDEO_BACKEND,
                height=video_height,
                width=video_width,
                interpolation="linear",
            ),
        ]
        if use_color_jitter:
            transforms.append(
                VideoColorJitter(
                    apply_to=vk,
                    backend=_VIDEO_BACKEND,
                    brightness=0.1,
                    contrast=0.1,
                    saturation=0.1,
                    hue=0.02,
                )
            )
        transforms.extend(
            [
                VideoToNumpy(apply_to=vk, backend=_VIDEO_BACKEND),
                StateActionToTensor(apply_to=state_k),
                StateActionTransform(
                    apply_to=state_k,
                    normalization_modes={"state.state": "q99"},
                ),
                StateActionToTensor(apply_to=action_k),
                StateActionTransform(
                    apply_to=action_k,
                    normalization_modes={"action.actions": "q99"},
                ),
                ConcatTransform(
                    apply_to=[],
                    video_concat_order=vk,
                    state_concat_order=state_k,
                    action_concat_order=action_k,
                ),
                DreamTransform(
                    default_instruction=default_instruction,
                    language_dropout_prob=language_dropout_prob,
                    always_use_default_instruction=always_use_default_instruction,
                    max_state_dim=max_state_dim,
                    max_action_dim=max_action_dim,
                    max_length=max_length,
                    state_horizon=state_horizon,
                    action_horizon=action_horizon,
                    tokenizer_path=tokenizer_path,
                    embodiment_tag_mapping=embodiment_tag_mapping,
                ),
            ]
        )

        return ComposedModalityTransform(transforms=transforms)
