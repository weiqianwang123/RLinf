"""Fail fast if the cluster runtime is missing DreamZero dependencies."""

from __future__ import annotations

import importlib
from tempfile import TemporaryDirectory


REQUIRED_MODULES = [
    ("tree", "dm_tree"),
    ("av", "av"),
    ("decord", "decord2"),
    ("cv2", "opencv-python"),
    ("hydra", "hydra-core"),
    ("omegaconf", "omegaconf"),
    ("torch", "torch from base image"),
    ("torchvision", "torchvision from base image"),
    ("transformers", "transformers"),
    ("tokenizers", "tokenizers"),
    ("huggingface_hub", "huggingface_hub"),
    ("accelerate", "accelerate"),
    ("peft", "peft"),
    ("deepspeed", "deepspeed"),
    ("diffusers", "diffusers"),
    ("safetensors", "safetensors"),
    ("einops", "einops"),
    ("datasets", "datasets"),
    ("pandas", "pandas"),
    ("yaml", "PyYAML"),
    ("albumentations", "albumentations"),
    ("imageio", "imageio"),
    ("timm", "timm"),
    ("tyro", "tyro"),
    ("wandb", "wandb"),
    ("gymnasium", "gymnasium"),
    ("tianshou", "tianshou"),
    ("mediapy", "mediapy"),
    ("openpi_client", "openpi-client"),
    ("websockets", "websockets"),
    ("websockets.asyncio.server", "websockets>=13 asyncio server API"),
]

REQUIRED_VERSIONS = {
    "accelerate": "1.13.0",
    "huggingface_hub": "0.34.0",
    "tokenizers": "0.22.2",
    "transformers": "4.56.0",
    "websockets": "15.0.1",
}


def verify_fsdp2_training_arguments() -> dict:
    from transformers import TrainingArguments

    with TemporaryDirectory() as output_dir:
        args = TrainingArguments(
            output_dir=output_dir,
            fsdp="full_shard auto_wrap",
            fsdp_config={
                "fsdp_version": 2,
                "transformer_layer_cls_to_wrap": "CausalWanAttentionBlock",
                "state_dict_type": "FULL_STATE_DICT",
                "backward_prefetch": "NO_PREFETCH",
                "forward_prefetch": False,
                "use_orig_params": True,
                "sync_module_states": True,
                "cpu_ram_efficient_loading": False,
                "activation_checkpointing": True,
            },
        )

    parsed_config = dict(args.fsdp_config)
    if parsed_config.get("version") != 2:
        raise RuntimeError(
            "Transformers did not parse fsdp_config.fsdp_version=2 into "
            f"version=2: {parsed_config}"
        )
    return parsed_config


def verify_torch_fsdp2_api() -> None:
    from torch.distributed._composable.fsdp import fully_shard  # noqa: F401
    from torch.distributed.fsdp import FSDPModule  # noqa: F401


def main() -> None:
    missing = []
    version_errors = []
    versions = []
    for module_name, package_name in REQUIRED_MODULES:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - report import-time dependency errors too.
            missing.append(f"{module_name} ({package_name}): {exc}")
            continue
        version = getattr(module, "__version__", "unknown")
        versions.append(f"{module_name}={version}")
        expected_version = REQUIRED_VERSIONS.get(module_name)
        if expected_version is not None and version != expected_version:
            version_errors.append(
                f"{module_name}: expected {expected_version}, got {version}"
            )

    if missing or version_errors:
        print("DreamZero cluster runtime preflight failed:")
        for item in missing:
            print(f"  - {item}")
        for item in version_errors:
            print(f"  - {item}")
        raise SystemExit(1)

    try:
        verify_torch_fsdp2_api()
        fsdp_config = verify_fsdp2_training_arguments()
    except Exception as exc:  # noqa: BLE001 - fail fast with the exact runtime issue.
        print("DreamZero FSDP2 preflight failed:")
        print(f"  - {exc}")
        raise SystemExit(1) from exc

    print("DreamZero cluster runtime deps OK")
    print(" ".join(versions))
    print(f"DreamZero FSDP2 preflight OK: fsdp_config={fsdp_config}")


if __name__ == "__main__":
    main()
