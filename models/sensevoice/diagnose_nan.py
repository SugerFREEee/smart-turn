"""
诊断 SenseVoice encoder 产生 NaN 的原因
"""
import os
import sys
import torch
import yaml
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from funasr.frontends.wav_frontend import WavFrontend
from funasr.models.sense_voice.model import SenseVoiceEncoderSmall
from datasets import load_from_disk
from models.whisper import train as base_train
import numpy as np

SENSEVOICE_MODEL_DIR = "/data/workspace/model/SenseVoiceSmall"
TRAIN_DATASET_PATH = "/data/workspace/pipecat/data/smart-turn-data-v3.1-train"


def load_encoder(model_dir):
    """加载 SenseVoice encoder"""
    with open(os.path.join(model_dir, "config.yaml"), "r") as f:
        config = yaml.safe_load(f)

    frontend_conf = config.get("frontend_conf", {})
    encoder_conf = config.get("encoder_conf") or config.get("audio_encoder_conf")

    frontend = WavFrontend(**frontend_conf)
    encoder = SenseVoiceEncoderSmall(input_size=frontend.output_size(), **encoder_conf)

    # 加载权重
    checkpoint = torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu")

    # 提取 encoder state dict
    state_dict = checkpoint
    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]

    encoder_state = {}
    for k, v in state_dict.items():
        if k.startswith("audio_encoder."):
            encoder_state[k.replace("audio_encoder.", "")] = v
        elif k.startswith("encoder."):
            encoder_state[k.replace("encoder.", "")] = v

    missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
    print(f"加载权重 - 缺少: {len(missing)}, 多余: {len(unexpected)}")

    return frontend, encoder


def test_frontend(frontend, audio_sample):
    """测试 frontend 输出"""
    print("\n=== 测试 Frontend ===")
    audio_tensor = torch.tensor(audio_sample, dtype=torch.float32).unsqueeze(0)
    audio_lengths = torch.tensor([audio_tensor.shape[1]], dtype=torch.int32)

    print(f"输入音频: shape={audio_tensor.shape}, dtype={audio_tensor.dtype}")
    print(f"  min={audio_tensor.min():.6f}, max={audio_tensor.max():.6f}, mean={audio_tensor.mean():.6f}")
    print(f"  NaN={torch.isnan(audio_tensor).sum()}, Inf={torch.isinf(audio_tensor).sum()}")

    features, feature_lengths = frontend(audio_tensor, audio_lengths)

    print(f"\nFrontend 输出: shape={features.shape}, dtype={features.dtype}")
    print(f"  min={features.min():.6f}, max={features.max():.6f}, mean={features.mean():.6f}")
    print(f"  NaN={torch.isnan(features).sum()}, Inf={torch.isinf(features).sum()}")

    return features, feature_lengths


def test_encoder(encoder, features, feature_lengths):
    """测试 encoder 输出"""
    print("\n=== 测试 Encoder ===")

    # 测试 FP32
    print("\n--- FP32 模式 ---")
    encoder_fp32 = encoder.float()
    features_fp32 = features.float()

    with torch.no_grad():
        outputs_fp32, _ = encoder_fp32(features_fp32, feature_lengths)

    print(f"Encoder 输出 (FP32): shape={outputs_fp32.shape}, dtype={outputs_fp32.dtype}")
    print(f"  min={outputs_fp32.min():.6f}, max={outputs_fp32.max():.6f}, mean={outputs_fp32.mean():.6f}")
    print(f"  NaN={torch.isnan(outputs_fp32).sum()}, Inf={torch.isinf(outputs_fp32).sum()}")

    # 测试 FP16
    if torch.cuda.is_available():
        print("\n--- FP16 模式 (CUDA) ---")
        encoder_fp16 = encoder.half().cuda()
        features_fp16 = features.half().cuda()
        lengths_cuda = feature_lengths.cuda()

        try:
            with torch.no_grad():
                outputs_fp16, _ = encoder_fp16(features_fp16, lengths_cuda)

            print(f"Encoder 输出 (FP16): shape={outputs_fp16.shape}, dtype={outputs_fp16.dtype}")
            print(f"  min={outputs_fp16.min():.6f}, max={outputs_fp16.max():.6f}, mean={outputs_fp16.mean():.6f}")
            print(f"  NaN={torch.isnan(outputs_fp16).sum()}, Inf={torch.isinf(outputs_fp16).sum()}")

            # 检查 FP16 溢出
            if outputs_fp16.abs().max() > 65000:
                print("  ⚠️  警告: FP16 接近溢出阈值 (65504)！")
        except RuntimeError as e:
            print(f"  ❌ FP16 测试失败: {e}")
            print("  ⚠️  SenseVoice encoder 可能不完全支持 FP16！")
            print("  建议: 不要使用 fp16=True，或者只在分类头使用混合精度")
    else:
        print("\n--- FP16 模式 ---")
        encoder_fp16 = encoder.half()
        features_fp16 = features.half()

        try:
            with torch.no_grad():
                outputs_fp16, _ = encoder_fp16(features_fp16, feature_lengths)

            print(f"Encoder 输出 (FP16): shape={outputs_fp16.shape}, dtype={outputs_fp16.dtype}")
            print(f"  min={outputs_fp16.min():.6f}, max={outputs_fp16.max():.6f}, mean={outputs_fp16.mean():.6f}")
            print(f"  NaN={torch.isnan(outputs_fp16).sum()}, Inf={torch.isinf(outputs_fp16).sum()}")
        except RuntimeError as e:
            print(f"  ❌ FP16 测试失败: {e}")
            print("  ⚠️  SenseVoice encoder 可能不完全支持 FP16！")
            print("  建议: 不要使用 fp16=True，或者只在分类头使用混合精度")


def main():
    print("开始诊断 SenseVoice NaN 问题...")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 可用: {torch.cuda.is_available()}")

    # 加载 encoder
    frontend, encoder = load_encoder(SENSEVOICE_MODEL_DIR)

    # 加载一个样本
    print(f"\n加载数据集: {TRAIN_DATASET_PATH}")
    dataset = base_train.load_dataset_at(TRAIN_DATASET_PATH)
    sample = dataset[0]
    audio_array = sample["audio"]["array"]

    print(f"音频样本: {len(audio_array)} samples, {len(audio_array)/16000:.2f} 秒")

    # 测试 frontend
    features, feature_lengths = test_frontend(frontend, audio_array)

    # 测试 encoder
    test_encoder(encoder, features, feature_lengths)

    # 检查权重
    print("\n=== 检查 Encoder 权重 ===")
    for name, param in encoder.named_parameters():
        nan_count = torch.isnan(param).sum()
        inf_count = torch.isinf(param).sum()
        if nan_count > 0 or inf_count > 0:
            print(f"❌ {name}: NaN={nan_count}, Inf={inf_count}")
        else:
            print(f"✓ {name}: shape={param.shape}, min={param.min():.6f}, max={param.max():.6f}")


if __name__ == "__main__":
    main()
