import torch
import torchaudio
from transformers import AutoProcessor, SeamlessM4TModel, SeamlessM4Tv2ForSpeechToText
import requests
import os
import soundfile as sf # 导入 soundfile 用于可能的保存操作

# def process_long_audio(audio_path, chunk_length_sec=30):
#     # 加载音频并分割
#     audio, sr = torchaudio.load_with_torchcodec(audio_path)
#     samples_per_chunk = int(chunk_length_sec * sr)
    
#     results = []
#     for i in range(0, audio.shape[1], samples_per_chunk):
#         chunk = audio[:, i:i+samples_per_chunk]
        
#         inputs = processor(
#             audios=chunk,
#             return_tensors="pt",
#             sampling_rate=sr
#         ).to("cuda")
        
#         outputs = model.generate(
#             **inputs,
#             tgt_lang="eng",
#             max_new_tokens=500,
#             num_beams=5,
#             early_stopping=False  # 禁用提前停止
#         )
#         text = processor.batch_decode(outputs[0], skip_special_tokens=True)[0]
#         results.append(text)
    
#     return " ".join(results)

# --- 1. 模型加载 ---
# 确保你已经安装了 transformers, torch, torchaudio, requests, soundfile, sentencepiece
print("正在加载 SeamlessM4T-v2 模型...")
# 使用 Hugging Face Hub 上的官方模型 ID
MODEL_ID = "facebook/seamless-streaming"
# 自动选择可用的设备 (GPU/CPU/MPS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.backends.mps.is_available():
    DEVICE = "mps" # 针对 Apple Silicon (M1/M2/M3) 的优化

try:
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    # to(DEVICE) 将模型移动到指定设备
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(MODEL_ID).to(DEVICE) 
    print(f"模型已成功加载到设备: {DEVICE}")
except Exception as e:
    print(f"模型加载失败: {e}")
    exit()


print(f"默认参数: {model.generation_config}")
# full_text = process_long_audio("output_audio_1_min.wav")
# print(f"完整识别结果: {full_text}")


try:
    audio, orig_freq = torchaudio.load_with_torchcodec("output_audio_1_min.wav")
except Exception as e:
    print(f"torchaudio 加载文件失败: {e}")
    exit()


print(f"{orig_freq}")
audio_inputs = processor(audios=audio, return_tensors="pt", sampling_rate=16_000).to(DEVICE)

with torch.no_grad():
    
    # --- 步骤 4.1: 生成识别出的英文文本 (ASR) ---
    print("\n正在识别英文原文 (ASR)...")
    
    # 关键：tgt_lang 设置为 "eng"，表示目标是转写成英文
    # SeamlessM4T会自动检测源语言是英语，所以这实际上是ASR任务
    asr_output_tokens = model.generate(
        **audio_inputs,
        tgt_lang="eng",
        max_new_tokens=10000,      # 大幅增加token限制
        num_beams=150,             # 提高束搜索宽度
        early_stopping=False,     # 禁用提前停止
        length_penalty=2.0,      # 鼓励更长输出
        no_repeat_ngram_size=3,   # 减少重复
    )
    
    print(f'{asr_output_tokens}')
    transcribed_text = processor.batch_decode(asr_output_tokens)
    print(f"  [识别原文 - ASR]: {transcribed_text}")

    # --- 步骤 4.2: 生成翻译出的中文文本 (S2TT) ---
    print("正在翻译为中文文本 (S2TT)...")
    
    # 关键：tgt_lang 设置为 "cmn"，表示目标是翻译成中文
    translation_output_tokens = model.generate(
        **audio_inputs,
        tgt_lang="cmn",
        max_new_tokens=1000,      # 大幅增加token限制
        num_beams=50,             # 提高束搜索宽度
        early_stopping=False,     # 禁用提前停止
        length_penalty=2.0,      # 鼓励更长输出
        no_repeat_ngram_size=3
    )
    
    translated_text = processor.batch_decode(translation_output_tokens, skip_special_tokens=True)
    print(f"  [翻译结果 - S2TT]: {translated_text}")


