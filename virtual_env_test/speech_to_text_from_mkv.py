from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import numpy as np

from pydub import AudioSegment

audio = AudioSegment.from_file("output_audio_1_min.mkv")
waveform = audio.get_array_of_samples()
sample_rate = audio.frame_rate
channels = audio.channels

print("采样率:", sample_rate)
#print("数据类型:", waveform.dtype)
#print("维度:", waveform.shape)

import numpy as np


import numpy as np
from scipy.signal import resample

# 重采样到 16kHz
# target_sample_rate = 16000
# if sample_rate != target_sample_rate:
#     num_samples = int(len(waveform) * target_sample_rate / sample_rate)
#     waveform = resample(waveform, num_samples)
#     sample_rate = target_sample_rate

# 转换为 float32
waveform = np.array(audio.get_array_of_samples(), dtype=np.float32) / 32768.0  # 归一化到 [-1, 1]

print("采样率:", sample_rate)
#print("数据类型:", waveform.dtype)
#print("维度:", waveform.shape)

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

print("识别结果：", rec_result[0]['text'])
