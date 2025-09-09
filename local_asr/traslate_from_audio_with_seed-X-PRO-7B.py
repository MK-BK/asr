import soundfile
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import numpy as np
waveform, sample_rate = soundfile.read("output_audio_1_min.wav")
waveform = np.mean(waveform, axis=1)  

print("采样率:", sample_rate)
print("数据类型:", waveform.dtype)
print("维度:", waveform.shape)

import numpy as np
from scipy.signal import resample

# 重采样到 16kHz
target_sample_rate = 16000
if sample_rate != target_sample_rate:
    num_samples = int(len(waveform) * target_sample_rate / sample_rate)
    waveform = resample(waveform, num_samples)
    sample_rate = target_sample_rate

# 转换为 float32
waveform = waveform.astype(np.float32)
print("采样率:", sample_rate)
print("数据类型:", waveform.dtype)
print("维度:", waveform.shape)

#asr_pipeline = pipeline(
#     task=Tasks.auto_speech_recognition,
#     model='iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch', model_revision="v2.0.4",
#     vad_model='iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', vad_model_revision="v2.0.4",
#     punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', punc_model_revision="v2.0.3",
    # spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
    # spk_model_revision="v2.0.2",
# )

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
print("识别时间:", time.strftime("%H:%M:%S"))

print("识别结果：", rec_result[0]['text'])

import requests

url = "http://192.168.0.61:9000/v1/completions"
headers = {
    "Content-Type": "application/json",
}
data = {
    "prompt": f"{rec_result[0]['text']} <zh>",
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 512,
    "echo": False
}

response = requests.post(url, headers=headers, json=data)
result = response.json()
print("翻译时间:", time.strftime("%H:%M:%S"))
print("result", result)
