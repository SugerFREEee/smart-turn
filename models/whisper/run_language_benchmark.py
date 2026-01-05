#!/usr/bin/env python3
"""Run Smart Turn accuracy evaluation for selected languages."""

import argparse
import glob
import os
import sys
from typing import Dict, List, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from datasets import Audio, Dataset, DatasetDict, load_dataset, load_from_disk
from transformers import WhisperFeatureExtractor

import benchmark
import train

DEFAULT_MODEL_PATH = "/data/workspace/model/turn/whisper-small/final_model/model_fp32.onnx"
DEFAULT_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-test"
DEFAULT_LANGUAGES = ["eng", "zho"]


def _parse_languages(raw_value: str) -> Optional[List[str]]:
    if not raw_value or raw_value.strip().lower() == "all":
        return None
    languages = [lang.strip() for lang in raw_value.split(",") if lang.strip()]
    return languages or None


def _load_dataset(dataset_path: str) -> Dataset:
    """Load Hugging Face dataset from disk or a Parquet-based repo."""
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
    language_codes: List[str],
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate Smart Turn accuracy focusing on specific languages."
    )
    parser.add_argument(
        "--model-path",
        default=DEFAULT_MODEL_PATH,
        help="Path to the ONNX model to evaluate",
    )
    parser.add_argument(
        "--dataset-path",
        default=DEFAULT_DATASET_PATH,
        help="Path to the dataset (save_to_disk directory or Parquet repo)",
    )
    parser.add_argument(
        "--languages",
        default="eng,zho",
        help="Comma-separated language codes; use 'all' to keep every language",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for evaluation (default: 256)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit for the number of samples",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    languages = _parse_languages(args.languages)

    hf_dataset = _load_dataset(args.dataset_path)
    benchmark.log_progress(f"Dataset loaded with {len(hf_dataset):,} samples")

    hf_dataset = _filter_languages(hf_dataset, languages)
    feature_extractor = WhisperFeatureExtractor(chunk_length=8)
    ondemand_dataset = train.OnDemandSmartTurnDataset(hf_dataset, feature_extractor)

    benchmark.log_progress(
        f"Evaluating {args.model_path} (batch_size={args.batch_size}, limit={args.limit})"
    )
    results = benchmark.run_accuracy(
        onnx_path=args.model_path,
        dataset=ondemand_dataset,
        limit=args.limit,
        batch_size=args.batch_size,
    )

    overall = results["overall"]
    per_language = results.get("per_language", {})
    summary_languages = languages or DEFAULT_LANGUAGES

    print("\n================= Evaluation =================")
    print(f"Model: {args.model_path}")
    print(f"Total samples: {overall['sample_count']}")
    print(f"Overall accuracy: {overall['accuracy']:.2f}%")
    print(f"Overall precision: {overall['precision']:.3f}")
    print(f"Overall recall: {overall['recall']:.3f}")
    print(f"Overall F1: {overall['f1']:.3f}")

    print("\nPer-language summary:")
    print(_summarize_language_metrics(per_language, summary_languages))
    print("============================================\n")


if __name__ == "__main__":
    main()
