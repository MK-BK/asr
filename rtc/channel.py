import os
import logging
import torch
import soundfile
import numpy as np # <-- 确保导入了 NumPy

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from modelscope.utils.logger import get_logger

# --- 配置 ---
logger = get_logger(log_level=logging.CRITICAL)
logger.setLevel(logging.CRITICAL)


# --- 初始化 Pipeline ---
print("Initializing ASR Pipeline...")
inference_pipeline = pipeline(
    task=Tasks.auto_speech_recognition,
    model='iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online',
    model_revision='v2.0.4', # 使用 master 可能不稳定，建议用 v2.0.4
    disable_update=True
)
print("Pipeline initialized.")

# --- 读取音频 ---
# 替换为你的本地双声道文件名
wav_path = "output_audio_4_min.wav" 
print(f"Loading audio from: {wav_path}")

try:
    speech_multi_channel, sample_rate = soundfile.read(wav_path)
except Exception as e:
    print(f"Error reading audio file: {e}")
    exit()

print(f"Original audio shape: {speech_multi_channel.shape}, Dimensions: {speech_multi_channel.ndim}")

# 【核心修复】检查并转换为单声道
if speech_multi_channel.ndim > 1:
    print("Multi-channel audio detected. Converting to mono by averaging channels...")
    # axis=1 表示沿着声道维度进行平均
    speech = np.mean(speech_multi_channel, axis=1)
else:
    speech = speech_multi_channel

print(f"Converted to mono. New audio shape: {speech.shape}, Dimensions: {speech.ndim}")

# 后续所有代码都使用一维的 `speech` 变量
speech_length = speech.shape[0]

if sample_rate != 16000:
    # 注意：如果你的音频不是16kHz，重采样应该在转为单声道之后进行
    raise ValueError(f"Audio sample rate must be 16000 Hz, but got {sample_rate}")

# --- 流式处理参数 ---
cache = {}
chunk_size = [5, 10, 5]
stride_size = chunk_size[1] * 960

print(f"Audio length: {speech_length} samples ({speech_length/sample_rate:.2f}s)")
print(f"Stride size: {stride_size} samples")

# --- 【正确且稳定的循环逻辑】 ---
for sample_offset in range(0, speech_length, stride_size):
    end_offset = sample_offset + stride_size
    is_final = end_offset >= speech_length

    speech_chunk_1d = speech[sample_offset:end_offset]

    if is_final and len(speech_chunk_1d) < stride_size:
        padding_1d = np.zeros(stride_size - len(speech_chunk_1d), dtype=speech.dtype)
        speech_chunk_1d = np.concatenate([speech_chunk_1d, padding_1d])

    speech_chunk_2d = np.expand_dims(speech_chunk_1d, axis=0)
    
    res = inference_pipeline(
        speech_chunk_2d,
        cache=cache, 
        is_final=is_final
    )

    print(f"+++++++++++++++{res}")
    if res and res[0] and res[0].get("text"):
        print(f"Recognition Result: '{res[0]['text']}'")

print("\n--- Processing finished ---")