import argparse
import copy
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Union

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import torch
import yaml
from datasets import concatenate_datasets
from torch import nn
from torch.utils.data import Dataset
from transformers import Trainer, TrainingArguments
from transformers.trainer_utils import IntervalStrategy

from models.whisper import train as base_train
from logger import ProgressLoggerCallback, log, log_dataset_statistics, log_dependencies, log_model_structure

from funasr.frontends.wav_frontend import WavFrontend
from funasr.models.sense_voice.model import SenseVoiceEncoderSmall

TRAIN_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-train"
TEST_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-test"

FUNASR_MODEL_DIR = "/data/workspace/model/FunAudioLLM/Fun-ASR-Nano-2512"
DEFAULT_CONFIG = copy.deepcopy(base_train.CONFIG)
DEFAULT_CONFIG.update(
    {
        "run_name_prefix": "v3.1-funasr-nano",
        "train_batch_size": 256,
        "eval_batch_size": 128,
        "learning_rate": 3e-5,
        "num_epochs": 5,
        "base_model_path": FUNASR_MODEL_DIR,
        "dataloader_num_workers": 8,
        "dataloader_prefetch_factor": 4,
    }
)


class FunASRFeatureExtractorOutput:
    def __init__(self, input_features: torch.Tensor, input_lengths: int):
        self.input_features = input_features
        self.input_lengths = input_lengths


class FunASRFeatureExtractor:
    def __init__(self, frontend: WavFrontend):
        self.frontend = frontend
        self.sample_rate = frontend.fs

    def __call__(
        self,
        audio_array,
        sampling_rate=16000,
        return_tensors="pt",
        padding="longest",
        max_length=None,
        truncation=False,
        do_normalize=True,
    ) -> FunASRFeatureExtractorOutput:
        if sampling_rate != self.sample_rate:
            raise ValueError(f"Expected sampling rate {self.sample_rate}, got {sampling_rate}")

        audio_tensor = torch.tensor(audio_array, dtype=torch.float32).unsqueeze(0)
        audio_lengths = torch.tensor([audio_tensor.shape[1]], dtype=torch.int32)

        features, feature_lengths = self.frontend(audio_tensor, audio_lengths)

        return FunASRFeatureExtractorOutput(
            input_features=features.squeeze(0),
            input_lengths=int(feature_lengths.squeeze(0)),
        )


class FunASRSmartTurnDataset(Dataset):
    def __init__(self, hf_dataset, feature_extractor: FunASRFeatureExtractor, max_audio_seconds: int = 8):
        self.dataset = hf_dataset
        self.feature_extractor = feature_extractor
        self.max_audio_seconds = max_audio_seconds

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        audio_array = sample["audio"]["array"]
        audio_array = base_train.truncate_audio_to_last_n_seconds(audio_array, n_seconds=self.max_audio_seconds)
        label = 1 if sample["endpoint_bool"] else 0

        features = self.feature_extractor(
            audio_array,
            sampling_rate=16000,
            return_tensors="pt",
            padding="longest",
            truncation=True,
            do_normalize=True,
        )

        return {
            "input_features": features.input_features,
            "input_lengths": torch.tensor(features.input_lengths, dtype=torch.long),
            "labels": torch.tensor(label, dtype=torch.long),
            "language": sample.get("language", "eng"),
            "dataset": sample.get("dataset", "unknown"),
            "midfiller": sample.get("midfiller", None),
            "endfiller": sample.get("endfiller", None),
        }


@dataclass
class FunASRDataCollator:
    pad_value: float = 0.0

    def __call__(self, features: List[Dict[str, Union[torch.Tensor, str, None]]]) -> Dict[str, torch.Tensor]:
        batch_size = len(features)
        feature_dims = features[0]["input_features"].shape[-1]
        lengths = torch.stack([f["input_lengths"] for f in features])
        max_length = int(lengths.max().item())

        batch_features = torch.full((batch_size, max_length, feature_dims), self.pad_value)

        for idx, feature in enumerate(features):
            current_length = int(feature["input_features"].shape[0])
            batch_features[idx, :current_length] = feature["input_features"]

        labels = torch.stack([f["labels"] for f in features])

        batch = {
            "input_features": batch_features,
            "input_lengths": lengths,
            "labels": labels,
        }

        if "language" in features[0]:
            batch["language"] = [f["language"] for f in features]
        if "midfiller" in features[0]:
            batch["midfiller"] = [f["midfiller"] for f in features]
        if "endfiller" in features[0]:
            batch["endfiller"] = [f["endfiller"] for f in features]
        if "dataset" in features[0]:
            batch["dataset"] = [f["dataset"] for f in features]

        return batch


class FunASRSmartTurnModel(nn.Module):
    def __init__(self, encoder: SenseVoiceEncoderSmall, hidden_size: int):
        super().__init__()
        self.encoder = encoder
        self.pool_attention = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.Tanh(),
            nn.Linear(256, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

        for module in self.classifier:
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.1)
                if module.bias is not None:
                    module.bias.data.zero_()

        for module in self.pool_attention:
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=0.1)
                if module.bias is not None:
                    module.bias.data.zero_()

    def forward(self, input_features, input_lengths, labels=None):
        encoder_outputs, _ = self.encoder(input_features, input_lengths)
        attention_weights = self.pool_attention(encoder_outputs)
        attention_weights = torch.nn.functional.softmax(attention_weights, dim=1)
        pooled = torch.sum(encoder_outputs * attention_weights, dim=1)

        logits = self.classifier(pooled)

        if labels is not None:
            pos_weight = ((labels == 0).sum() / (labels == 1).sum()).clamp(min=0.1, max=10.0)
            loss_fct = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            labels = labels.float()
            loss = loss_fct(logits.view(-1), labels.view(-1))

            probs = torch.sigmoid(logits.detach())
            return {"loss": loss, "logits": probs}

        probs = torch.sigmoid(logits)
        return {"logits": probs}


def build_feature_extractor_and_encoder(model_dir: str, load_pretrained: bool = True):
    with open(os.path.join(model_dir, "config.yaml"), "r") as f:
        funasr_config = yaml.safe_load(f)

    frontend_conf = funasr_config.get("frontend_conf", {})
    audio_encoder_conf = funasr_config.get("audio_encoder_conf", {})

    frontend = WavFrontend(**frontend_conf)
    feature_extractor = FunASRFeatureExtractor(frontend)

    input_size = frontend.output_size()
    encoder = SenseVoiceEncoderSmall(input_size=input_size, **audio_encoder_conf)

    if load_pretrained:
        checkpoint = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")
        state_dict = checkpoint["state_dict"]
        encoder_state = {
            k.replace("audio_encoder.", "", 1): v
            for k, v in state_dict.items()
            if k.startswith("audio_encoder.")
        }
        missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)

        if missing:
            log.warning(f"Missing keys when loading Fun-ASR encoder: {missing}")
        if unexpected:
            log.warning(f"Unexpected keys when loading Fun-ASR encoder: {unexpected}")

        if audio_encoder_conf.get("freeze", True):
            for param in encoder.parameters():
                param.requires_grad = False
            encoder.eval()

    hidden_size = encoder.output_size()

    return feature_extractor, encoder, hidden_size


def prepare_datasets(feature_extractor, config):
    log.info("Preparing datasets for Fun-ASR training...")

    datasets_training = config["datasets_training"]
    datasets_test = config["datasets_test"]

    training_splits = []
    eval_splits = []
    test_splits = {}

    for dataset_path in datasets_training:
        dataset_name = dataset_path.split("/")[-1]
        log.info(f"Loading training dataset '{dataset_name}'...")
        full_dataset = base_train.load_dataset_at(dataset_path)
        dataset_dict = full_dataset.train_test_split(test_size=0.1, seed=42)
        training_splits.append(dataset_dict["train"])
        eval_splits.append(dataset_dict["test"])

    merged_training_dataset = concatenate_datasets(training_splits).shuffle(seed=42)
    merged_eval_dataset = concatenate_datasets(eval_splits)

    for dataset_path in datasets_test:
        dataset_name = dataset_path.split("/")[-1]
        test_dataset = base_train.load_dataset_at(dataset_path)
        test_splits[dataset_name] = test_dataset

    merged_test_dataset = concatenate_datasets(list(test_splits.values())).shuffle(seed=42)

    wrapped_training = FunASRSmartTurnDataset(merged_training_dataset, feature_extractor)
    wrapped_eval = FunASRSmartTurnDataset(merged_eval_dataset, feature_extractor)
    wrapped_test_splits = {name: FunASRSmartTurnDataset(dataset, feature_extractor) for name, dataset in test_splits.items()}
    wrapped_test_merged = FunASRSmartTurnDataset(merged_test_dataset, feature_extractor)

    return {
        "training": wrapped_training,
        "eval": wrapped_eval,
        "test": wrapped_test_splits,
        "test_merged": wrapped_test_merged,
        "raw_datasets": {"training": merged_training_dataset, "eval": merged_eval_dataset, "test": test_splits},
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


def build_config(args) -> dict:
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["datasets_training"] = [args.train_dataset or TRAIN_DATASET_PATH]
    config["datasets_test"] = [args.test_dataset or TEST_DATASET_PATH]

    if args.train_batch_size:
        config["train_batch_size"] = args.train_batch_size
    if args.eval_batch_size:
        config["eval_batch_size"] = args.eval_batch_size
    if args.learning_rate:
        config["learning_rate"] = args.learning_rate
    if args.num_epochs:
        config["num_epochs"] = args.num_epochs
    if args.dataloader_workers:
        config["dataloader_num_workers"] = args.dataloader_workers
    if args.dataloader_prefetch:
        config["dataloader_prefetch_factor"] = args.dataloader_prefetch
    if args.model_dir:
        config["base_model_path"] = args.model_dir

    apply_profile(config, args.profile)
    return config


def run_training(args):
    if args.pytorch_alloc_conf:
        os.environ["PYTORCH_ALLOC_CONF"] = args.pytorch_alloc_conf

    config = build_config(args)

    if args.dry_run:
        print(json.dumps(config, indent=2))
        return

    log_dependencies()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = f"{config['run_name_prefix']}-{timestamp}"
    Path(f"/data/output/{run_name}").mkdir(parents=True, exist_ok=True)

    feature_extractor, encoder, hidden_size = build_feature_extractor_and_encoder(config["base_model_path"])
    model = FunASRSmartTurnModel(encoder=encoder, hidden_size=hidden_size)

    try:
        log_model_structure(model, config)
    except AttributeError as exc:
        log.warning(f"Unable to log model structure due to missing attributes: {exc}")

    datasets = prepare_datasets(feature_extractor, config)

    log_dataset_statistics("training", datasets["training"])
    log_dataset_statistics("eval", datasets["eval"])
    for dataset_name, dataset in datasets["test"].items():
        log_dataset_statistics(f"test_{dataset_name}", dataset)

    training_args = TrainingArguments(
        output_dir=f"/data/output/{run_name}",
        per_device_train_batch_size=config["train_batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        num_train_epochs=config["num_epochs"],
        eval_strategy=IntervalStrategy.STEPS,
        gradient_accumulation_steps=1,
        eval_steps=config["eval_steps"],
        save_steps=config["save_steps"],
        logging_steps=config["logging_steps"],
        load_best_model_at_end=False,
        metric_for_best_model="f1",
        greater_is_better=True,
        learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"],
        weight_decay=config["weight_decay"],
        lr_scheduler_type="cosine",
        report_to=[],
        dataloader_num_workers=config["dataloader_num_workers"],
        dataloader_prefetch_factor=config["dataloader_prefetch_factor"],
        dataloader_pin_memory=True,
        tf32=False,
        disable_tqdm=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["training"],
        eval_dataset=datasets["eval"],
        compute_metrics=base_train.compute_metrics,
        data_collator=FunASRDataCollator(),
        callbacks=[ProgressLoggerCallback(log_interval=config["logging_steps"])],
    )

    trainer.add_callback(base_train.ExternalEvaluationCallback(test_datasets=datasets["test"], trainer=trainer))

    log.info("Starting Fun-ASR training run...")
    trainer.train()

    final_save_path = f"{training_args.output_dir}/funasr_final_model"
    os.makedirs(final_save_path, exist_ok=True)
    trainer.save_model(final_save_path)

    base_train.final_evaluate(trainer, datasets["training"], "train")
    base_train.final_evaluate(trainer, datasets["eval"], "eval")
    base_train.final_evaluate(trainer, datasets["test_merged"], "test")

    log.info(f"Training run complete. Model saved to {final_save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Smart-Turn models with Fun-ASR-Nano-2512 encoder.")
    parser.add_argument("--train-dataset", type=str, default=TRAIN_DATASET_PATH, help="Path to training dataset.")
    parser.add_argument("--test-dataset", type=str, default=TEST_DATASET_PATH, help="Path to test dataset.")
    parser.add_argument("--model-dir", type=str, default=FUNASR_MODEL_DIR, help="Path to Fun-ASR model directory.")
    parser.add_argument("--train-batch-size", type=int, default=None, help="Override train batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=None, help="Override eval batch size.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--num-epochs", type=int, default=None, help="Override number of epochs.")
    parser.add_argument("--dataloader-workers", type=int, default=None, help="Override dataloader workers.")
    parser.add_argument("--dataloader-prefetch", type=int, default=None, help="Override dataloader prefetch factor.")
    parser.add_argument("--profile", choices=["safe", "balanced", "fast"], default="balanced", help="Runtime profile.")
    parser.add_argument("--pytorch-alloc-conf", type=str, default=None, help="Set PYTORCH_ALLOC_CONF.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved config without training.")
    return parser.parse_args()


def main():
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
