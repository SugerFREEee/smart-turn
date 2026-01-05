import argparse
import copy
import json
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import train

TRAIN_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-train"
TEST_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-test"

MODEL_PRESETS = {
    "whisper-base": {
        "base_model_name": "openai/whisper-base",
        "run_name_prefix": "v3.1-base",
        "train_batch_size": 256,
        "eval_batch_size": 128,
        "learning_rate": 3e-5,
        "num_epochs": 5,
    },
    "whisper-small": {
        "base_model_name": "openai/whisper-small",
        "run_name_prefix": "v3.1-small",
        "train_batch_size": 128,
        "eval_batch_size": 64,
        "learning_rate": 2e-5,
        "num_epochs": 6,
    },
}


def apply_profile(config: dict, profile: str):
    profile = profile or "balanced"

    if profile == "balanced":
        return

    if profile == "safe":
        config["train_batch_size"] = max(8, config["train_batch_size"] // 2)
        config["eval_batch_size"] = max(8, config["eval_batch_size"] // 2)
        config["dataloader_num_workers"] = max(1, config.get("dataloader_num_workers", 4) // 2)
        config["dataloader_prefetch_factor"] = max(1, config.get("dataloader_prefetch_factor", 2) // 2 or 1)
    elif profile == "fast":
        config["train_batch_size"] = max(8, config["train_batch_size"] * 2)
        config["eval_batch_size"] = max(8, config["eval_batch_size"] * 2)
        config["dataloader_num_workers"] = max(1, config.get("dataloader_num_workers", 4) * 2)
        config["dataloader_prefetch_factor"] = max(1, config.get("dataloader_prefetch_factor", 2) * 2)
    else:
        raise ValueError(f"Unknown profile: {profile}")

    config["runtime_profile"] = profile


def _build_config(model_key: str) -> dict:
    if model_key not in MODEL_PRESETS:
        available = ", ".join(MODEL_PRESETS)
        raise ValueError(f"Unknown model preset '{model_key}'. Available: {available}")

    base_config = copy.deepcopy(train.CONFIG)
    preset = MODEL_PRESETS[model_key]

    base_config.update(preset)
    base_config["datasets_training"] = [TRAIN_DATASET_PATH]
    base_config["datasets_test"] = [TEST_DATASET_PATH]

    return base_config


def run_training(model_key: str, overrides: dict, profile: str, dry_run: bool = False):
    config = _build_config(model_key)
    run_suffix = model_key.replace("whisper-", "")
    apply_profile(config, profile)
    if overrides.get("train_batch_size") is not None:
        config["train_batch_size"] = overrides["train_batch_size"]
    if overrides.get("eval_batch_size") is not None:
        config["eval_batch_size"] = overrides["eval_batch_size"]
    if overrides.get("dataloader_num_workers") is not None:
        config["dataloader_num_workers"] = overrides["dataloader_num_workers"]
    if overrides.get("dataloader_prefetch_factor") is not None:
        config["dataloader_prefetch_factor"] = overrides["dataloader_prefetch_factor"]

    # Memory optimization overrides
    if overrides.get("gradient_accumulation_steps") is not None:
        config["gradient_accumulation_steps"] = overrides["gradient_accumulation_steps"]
    if overrides.get("gradient_checkpointing") is not None:
        config["gradient_checkpointing"] = overrides["gradient_checkpointing"]
    if overrides.get("fp16") is not None:
        config["fp16"] = overrides["fp16"]
    if overrides.get("bf16") is not None:
        config["bf16"] = overrides["bf16"]

    if dry_run:
        print(json.dumps(config, indent=2))
        return None

    train.CONFIG = config

    Path(f"/data/output/{config['run_name_prefix']}-{run_suffix}").mkdir(parents=True, exist_ok=True)

    return train.do_training_run(run_name_suffix=run_suffix)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Smart-Turn models with Whisper encoders.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_PRESETS.keys()),
        choices=list(MODEL_PRESETS.keys()),
        help="Model presets to train sequentially.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved config for each model without launching training.",
    )
    parser.add_argument(
        "--profile",
        choices=["safe", "balanced", "fast"],
        default="balanced",
        help="Preset balancing speed vs. memory usage.",
    )
    parser.add_argument(
        "--train-batch-size",
        type=int,
        default=None,
        help="Override per-device train batch size to control GPU memory.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=None,
        help="Override per-device eval batch size.",
    )
    parser.add_argument(
        "--dataloader-workers",
        type=int,
        default=None,
        help="Override DataLoader worker count (defaults to config).",
    )
    parser.add_argument(
        "--dataloader-prefetch",
        type=int,
        default=None,
        help="Override DataLoader prefetch factor.",
    )
    parser.add_argument(
        "--pytorch-alloc-conf",
        type=str,
        default=None,
        help="Set PYTORCH_ALLOC_CONF for CUDA memory behavior (e.g. expandable_segments:true,max_split_size_mb:64).",
    )
    # Memory optimization arguments
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="Number of gradient accumulation steps (reduces memory by using smaller effective batch size).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to save memory at the cost of ~20%% slower training.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable FP16 mixed precision training (saves ~50%% memory, requires GPU with FP16 support).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable BF16 mixed precision training (saves ~50%% memory, requires Ampere or newer GPU).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.pytorch_alloc_conf:
        os.environ["PYTORCH_ALLOC_CONF"] = args.pytorch_alloc_conf

    overrides = {
        "train_batch_size": args.train_batch_size,
        "eval_batch_size": args.eval_batch_size,
        "dataloader_num_workers": args.dataloader_workers,
        "dataloader_prefetch_factor": args.dataloader_prefetch,
        # Memory optimization
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "gradient_checkpointing": args.gradient_checkpointing,
        "fp16": args.fp16,
        "bf16": args.bf16,
    }

    for model_key in args.models:
        run_training(model_key, overrides=overrides, profile=args.profile, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

"""

python train_whisper_variants.py \
    --models whisper-base \
    --train-batch-size 256 \
    --eval-batch-size 128 \
    --dataloader-workers 6 \
    --dataloader-prefetch 3

python train_whisper_variants.py \
    --models whisper-small \
    --train-batch-size 64 \
    --eval-batch-size 32 \
    --dataloader-workers 2 \
    --dataloader-prefetch 1 \
    --fp16
"""
