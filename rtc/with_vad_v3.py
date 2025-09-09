import os
import signal  # for keyboard events handling (press "Ctrl+C" to terminate recording)
import sys

import dashscope
import pyaudio
from dashscope.audio.asr import *

from openai import OpenAI

import asyncio
import logging
import numpy as np

from aiohttp import web
from funasr import AutoModel

from scipy.signal import resample

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

import requests



vad_model = AutoModel(
    model="fsmn-vad", model_revision="v2.0.4",
    vad_kwargs={"max_single_segment_time": 1000},
    disable_update=True
)
        
asr_model_online = AutoModel(
    model="paraformer-zh-streaming",
    model_revision="v2.0.4",
    punc_model='ct-punc-c', punc_model_revision="v2.0.4",
    spk_model="cam++", spk_model_revision="v2.0.2",
    disable_update=True
)

asr_model_offline = pipeline(
    task=Tasks.auto_speech_recognition,
    model='iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch',model_revision="v2.0.4",
    punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',punc_model_revision="v2.0.3",
    disable_update=True
)

MODEL_SAMPLE_RATE = 16000

if __name__ == '__main__':
    print('Initializing ...')

    print("Press 'Ctrl+C' to stop recording and recognition...")

    mic = pyaudio.PyAudio()
    stream = mic.open(format=pyaudio.paInt16,
                        channels=1,
                        rate=16000,
                        input=True)

    while True:
        if stream:
            data_bytes = stream.read(32000, exception_on_overflow=False)

            waveform_int16 = np.frombuffer(data_bytes, dtype=np.int16)
            waveform = waveform_int16.astype(np.float32) / 32768.0


            vad_results = vad_model.generate(waveform)

            print(f"+++++++++++++++++ {vad_results}")
            if vad_results and vad_results[-1] and vad_results[-1].get('value'):
                last_segment = vad_results[-1]["value"][-1]
                start_sample = int(last_segment[0] / 1000 * MODEL_SAMPLE_RATE)
                end_sample = int(last_segment[1] / 1000 * MODEL_SAMPLE_RATE)
                
                # 切出完整的语音片段
                speech_segment = waveform[start_sample:end_sample]
                
                print(f"VAD 检测到一个完整语音片段，时长: {(end_sample-start_sample)/MODEL_SAMPLE_RATE:.2f}s")
                

                asr_results_offline = asr_model_offline(speech_segment)
                print(f"离线模型识别结果: {asr_results_offline}")
                if asr_results_offline and asr_results_offline[0].get("text"):
                    text = asr_results_offline[0]["text"]
        else:
            break
