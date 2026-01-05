#!/usr/bin/env python3
"""Evaluate Fun-ASR based Smart-Turn models on selected languages."""

import argparse
import glob
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import numpy as np
import torch
from datasets import Audio, Dataset, DatasetDict, load_dataset, load_from_disk
from safetensors.torch import load_file
from torch.utils.data import DataLoader, Subset

import benchmark
from train_fun_asr_nano import (
    FUNASR_MODEL_DIR,
    FunASRDataCollator,
    FunASRSmartTurnDataset,
    FunASRSmartTurnModel,
    build_feature_extractor_and_encoder,
)

DEFAULT_MODEL_DIRS = [
    "/data/workspace/model/turn/sensevoice/v3.1-funasr-nano-batchsize1024/funasr_final_model",
    "/data/workspace/model/turn/sensevoice/v3.1-funasr-nano-batchsize256/funasr_final_model",
]
DEFAULT_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-test"
DEFAULT_LANGUAGES = ["eng", "zho"]


def _parse_languages(raw_value: str) -> Optional[List[str]]:
    if not raw_value or raw_value.strip().lower() == "all":
        return None
    languages = [lang.strip() for lang in raw_value.split(",") if lang.strip()]
    return languages or None


def _load_dataset(dataset_path: str) -> Dataset:
    if os.path.isdir(dataset_path):
        try:
            benchmark.log_progress(f"Loading dataset via load_from_disk: {dataset_path}")
            loaded = load_from_disk(dataset_path)
            if isinstance(loaded, DatasetDict):
                return loaded["train"]
            return loaded
        except Exception as exc:
            data_dir = os.path.join(dataset_path, "data")
            parquet_glob = os.path.join(data_dir, "train-*.parquet")
            data_files = sorted(glob.glob(parquet_glob))
            if not data_files:
                raise RuntimeError(
                    f"Unable to load dataset at {dataset_path} and no Parquet shards were found"
                ) from exc
            benchmark.log_progress("load_from_disk failed, falling back to Parquet loader")
            dataset = load_dataset("parquet", data_files={"train": data_files})["train"]
            dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
            return dataset
    benchmark.log_progress(f"Loading dataset by identifier: {dataset_path}")
    loaded = load_dataset(dataset_path)
    if isinstance(loaded, DatasetDict):
        return loaded["train"]
    return loaded


def _filter_languages(dataset: Dataset, languages: Optional[List[str]]) -> Dataset:
    if not languages:
        return dataset
    allowed = {lang.lower() for lang in languages}
    benchmark.log_progress(f"Keeping samples for languages: {sorted(allowed)}")
    filtered = dataset.filter(lambda sample: sample.get("language", "").lower() in allowed)
    if len(filtered) == 0:
        raise ValueError("No samples left after language filtering; check provided codes.")
    benchmark.log_progress(f"Filtered samples: {len(filtered):,} (from {len(dataset):,})")
    return filtered


def _summarize_language_metrics(
    per_language: Dict[str, Dict[str, float]],
    language_codes: Sequence[str],
) -> str:
    lines = []
    for code in language_codes:
        metrics = per_language.get(code)
        display_name = benchmark.LANGUAGE_MAPPING.get(code, code)
        if not metrics:
            lines.append(f"- {code} ({display_name}): no samples available")
            continue
        lines.append(
            "- {code} ({display_name}): accuracy {acc:.2f}%, precision {prec:.3f}, "
            "recall {rec:.3f}, F1 {f1:.3f} (samples {count})".format(
                code=code,
                display_name=display_name,
                acc=metrics["accuracy"],
                prec=metrics["precision"],
                rec=metrics["recall"],
                f1=metrics["f1"],
                count=metrics["sample_count"],
            )
        )
    return "\n".join(lines)


def _resolve_model_dirs(raw_dirs: List[str]) -> List[str]:
    resolved = []
    for path in raw_dirs:
        model_dir = os.path.abspath(path)
        ckpt_path = os.path.join(model_dir, "model.safetensors")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"model.safetensors not found under {model_dir}")
        resolved.append(model_dir)
    return resolved


def _friendly_model_name(model_dir: str) -> str:
    base = os.path.basename(os.path.normpath(model_dir))
    parent = os.path.basename(os.path.dirname(os.path.normpath(model_dir)))
    return f"{parent}/{base}" if parent else base


def _build_eval_dataset(dataset_path: str, languages: Optional[List[str]], feature_extractor) -> FunASRSmartTurnDataset:
    hf_dataset = _load_dataset(dataset_path)
    benchmark.log_progress(f"Dataset loaded with {len(hf_dataset):,} samples")
    hf_dataset = _filter_languages(hf_dataset, languages)
    benchmark.log_progress("Wrapping dataset with Fun-ASR feature extractor")
    return FunASRSmartTurnDataset(hf_dataset, feature_extractor)


def _evaluate_single_model(
    model_path: str,
    model: FunASRSmartTurnModel,
    dataset,
    collator: FunASRDataCollator,
    batch_size: int,
    num_workers: int,
    device: torch.device,
):
    ckpt_path = os.path.join(model_path, "model.safetensors")
    benchmark.log_progress(f"Loading checkpoint: {ckpt_path}")
    state_dict = load_file(ckpt_path)
    model.cpu()
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    total_batches = len(loader)
    benchmark.log_progress(
        f"Evaluating {model_path} ({len(dataset):,} samples, {total_batches} batches)"
    )

    probs_all: List[np.ndarray] = []
    labels_all: List[np.ndarray] = []
    languages_all: List[str] = []
    datasets_all: List[str] = []

    samples_processed = 0
    overall_start = time.time()

    with torch.no_grad():
        for batch_idx, batch in enumerate(loader):
            batch_start = time.time()
            inputs = batch["input_features"].to(device)
            input_lengths = batch["input_lengths"].to(device)
            labels = batch["labels"].cpu().numpy().astype(np.int32)
            outputs = model(input_features=inputs, input_lengths=input_lengths)
            batch_probs = (
                outputs["logits"].detach().cpu().numpy().squeeze()  # logits already passed through sigmoid
            )
            if np.isscalar(batch_probs):
                batch_probs = np.asarray([batch_probs], dtype=np.float32)

            probs_all.append(batch_probs.astype(np.float32))
            labels_all.append(labels)
            languages_all.extend(list(batch.get("language", ["unknown"] * len(labels))))
            datasets_all.extend(list(batch.get("dataset", ["unknown"] * len(labels))))

            samples_processed += len(labels)

            if (batch_idx + 1) % max(1, total_batches // 20) == 0 or batch_idx + 1 == total_batches:
                elapsed = time.time() - overall_start
                rate = samples_processed / elapsed if elapsed > 0 else 0.0
                benchmark.log_progress(
                    f"  Batch {batch_idx + 1}/{total_batches} | Samples {samples_processed}/{len(dataset)} | "
                    f"Rate {rate:.1f} samples/s | Batch time {time.time() - batch_start:.2f}s"
                )

    probs_all = np.concatenate(probs_all, axis=0).astype(np.float32)
    labels_all = np.concatenate(labels_all, axis=0).astype(np.int32)

    overall_metrics = benchmark.compute_metrics_with_confusion(probs_all, labels_all)
    per_language = benchmark.compute_per_category_metrics(
        probs_all, labels_all, languages_all, "language"
    )
    per_dataset = benchmark.compute_per_category_metrics(
        probs_all, labels_all, datasets_all, "dataset"
    )

    return {
        "overall": overall_metrics,
        "per_language": per_language,
        "per_dataset": per_dataset,
        "total_samples": len(labels_all),
        "unique_languages": sorted(set(languages_all)),
        "unique_datasets": sorted(set(datasets_all)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Fun-ASR Smart-Turn models on selected languages."
    )
    parser.add_argument(
        "--model-dirs",
        nargs="+",
        default=DEFAULT_MODEL_DIRS,
        help="Paths to directories containing model.safetensors checkpoints.",
    )
    parser.add_argument(
        "--dataset-path",
        default=DEFAULT_DATASET_PATH,
        help="Dataset directory (save_to_disk or Parquet repo).",
    )
    parser.add_argument(
        "--languages",
        default="eng,zho",
        help="Comma-separated language codes; use 'all' to keep every language.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size for evaluation.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for the number of samples evaluated.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader workers to use (default: 0).",
    )
    parser.add_argument(
        "--funasr-base",
        type=str,
        default=FUNASR_MODEL_DIR,
        help="Path to the Fun-ASR base model directory containing config.yaml.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_dirs = _resolve_model_dirs(args.model_dirs)
    languages = _parse_languages(args.languages)

    feature_extractor, encoder, hidden_size = build_feature_extractor_and_encoder(
        args.funasr_base, load_pretrained=False
    )
    dataset = _build_eval_dataset(args.dataset_path, languages, feature_extractor)

    if args.limit is not None:
        limit = min(args.limit, len(dataset))
        dataset = Subset(dataset, list(range(limit)))
        benchmark.log_progress(f"Dataset limited to first {limit:,} samples")

    collator = FunASRDataCollator()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    benchmark.log_progress(f"Using device: {device}")

    model = FunASRSmartTurnModel(encoder=encoder, hidden_size=hidden_size)

    summary_languages = languages or DEFAULT_LANGUAGES

    for model_dir in model_dirs:
        results = _evaluate_single_model(
            model_path=model_dir,
            model=model,
            dataset=dataset,
            collator=collator,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
        )

        overall = results["overall"]
        per_language = results["per_language"]

        print("\n================= Evaluation =================")
        print(f"Model: {_friendly_model_name(model_dir)}")
        print(f"Samples evaluated: {overall['sample_count']}")
        print(f"Overall accuracy: {overall['accuracy']:.2f}%")
        print(f"Overall precision: {overall['precision']:.3f}")
        print(f"Overall recall: {overall['recall']:.3f}")
        print(f"Overall F1: {overall['f1']:.3f}")
        print(f"False positive rate: {overall['false_positive_rate']:.2f}%")
        print(f"False negative rate: {overall['false_negative_rate']:.2f}%")

        print("\nPer-language summary:")
        print(_summarize_language_metrics(per_language, summary_languages))
        print("============================================\n")


if __name__ == "__main__":
    main()
"""
python /data/workspace/pipecat/smart-turn/models/funasr/test_funasr_models.py \
    --model-dirs /data/workspace/model/turn/sensevoice/v3.1-funasr-nano-batchsize256/funasr_final_model 

python /data/workspace/pipecat/smart-turn/models/funasr/test_funasr_models.py \
    --model-dirs /data/workspace/model/turn/sensevoice/v3.1-funasr-nano-batchsize1024/funasr_final_model 

"""
