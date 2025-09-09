from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import numpy as np
from modelscope import AutoModelForCausalLM, AutoTokenizer
from pydub import AudioSegment
import re

model_name_or_path = "/root/llama-Factory/Qwen/Hunyuan-MT-7B"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
model = AutoModelForCausalLM.from_pretrained(model_name_or_path, device_map="auto")  # You may want to use bfloat16 and/or move to GPU here

audio = AudioSegment.from_mp3("meeting_sn1_12009.raw_nc.mp3")
waveform = audio.get_array_of_samples()
sample_rate = audio.frame_rate
channels = audio.channels

print("采样率:", sample_rate)

import numpy as np
from scipy.signal import resample

# 重采样到 16kHz
target_sample_rate = 16000
if sample_rate != target_sample_rate:
    num_samples = int(len(waveform) * target_sample_rate / sample_rate)
    waveform = resample(waveform, num_samples)
    sample_rate = target_sample_rate

waveform = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0  # 归一化到 [-1, 1]

print("采样率:", sample_rate)

asr_pipeline = pipeline(
    task=Tasks.auto_speech_recognition,
    model='iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch',
    model_revision="v2.0.4",
    vad_model_revision="v2.0.4",
    punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',
    punc_model_revision="v2.0.3"
)

import time
print("start 时间:", time.strftime("%H:%M:%S"))

rec_result = asr_pipeline(waveform)

print("end:", time.strftime("%H:%M:%S"))

print("识别结果：", len(rec_result[0]['text']))


def translate_text_chunk(text_chunk):
    """翻译单个文本块的函数"""

    messages = [
        {"role": "user", "content": f"Translate the following segment into Chinese, without additional explanation.\n\n{text_chunk}"},
    ]

    tokenized_chat = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt"
    )

    try:
        outputs = model.generate(tokenized_chat.to(model.device), max_new_tokens=2048)
        output_text = tokenizer.decode(outputs[0])
        return output_text
    except Exception as e:
        print(f"翻译文本块时出错: {e}")
        return f"[翻译失败: {text_chunk[:30]}...]" # 返回错误提示


def split_text_into_chunks(text, max_length=800):
    """
    将长文本切分成多个块，尽量按句子边界切分。
    max_length: 每个块的大致最大字符数。
    """
    # 使用正则表达式按句子结束符（。！？.!?）进行切分
    sentences = re.split(r'(?<=[。！？.!?])\s*', text)
    sentences = [s for s in sentences if s] # 移除空字符串
    
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) <= max_length:
            current_chunk += sentence
        else:
            if current_chunk: # 如果当前块不为空，先存起来
                chunks.append(current_chunk)
            current_chunk = sentence # 新的句子作为新块的开始
    
    if current_chunk: # 添加最后一个块
        chunks.append(current_chunk)
        
    return chunks

# 将识别出的长文本进行分块
text_chunks = split_text_into_chunks(rec_result[0]['text'])
print(f"\n原文被切分为 {len(text_chunks)} 个块进行翻译...")

start_time = time.time()
print(f'开始翻译时间: {time.strftime("%H:%M:%S")}')

for i, chunk in enumerate(text_chunks):
    print(f"  正在翻译第 {i+1}/{len(text_chunks)} 块...")
    translated_chunk = translate_text_chunk(chunk)
    print(f"原文:{chunk}")
    print(f"译文:{translated_chunk}")
    # time.sleep(1) # 加上少量延时，避免过于频繁地调用API触发限流


print(f'结束时间: {time.strftime("%H:%M:%S")}')