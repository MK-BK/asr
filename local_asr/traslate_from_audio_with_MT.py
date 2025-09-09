import soundfile
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import numpy as np
waveform, sample_rate = soundfile.read("output_audio_4_min.wav")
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

from datetime import datetime
print(f'开始时间: {datetime.now()}')
rec_result = asr_pipeline(waveform)
print(f'结束时间: {datetime.now()}')
print("识别结果：", rec_result[0]['text'])


from openai import OpenAI

client = OpenAI(
        # 若没有配置环境变量，请用阿里云百炼API Key将下行替换为：api_key="sk-xxx",
    api_key="sk-885e30a697e94883b1e26e1373497d95",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

translation_options = {
    "source_lang": "auto",
    "target_lang": "Chinese"
}

messages = [
    {
        "role": "user",
        "content": f"{rec_result[0]['text']}"
    }
]

completion = client.chat.completions.create(
    model="qwen-mt-turbo",
    messages=messages,
    extra_body={
        "translation_options": translation_options
    }
)

print(f'结束时间: {datetime.now()}')
print("翻译结果:",  completion.choices[0].message.content)
