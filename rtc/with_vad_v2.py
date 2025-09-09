import asyncio
import logging
import numpy as np

from aiohttp import web
from funasr import AutoModel

from scipy.signal import resample

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

import requests

CLIENT_SAMPLE_RATE = 48000
MODEL_SAMPLE_RATE = 16000

class FunASR_VAD_Session:
    """
    使用独立的 VAD 模型进行智能断句，并将完整句子送入 ASR 模型识别。
    """
    def __init__(self, ws):
        self.ws = ws
        
        self.vad_model = AutoModel(
            model="fsmn-vad", model_revision="v2.0.4",
            vad_kwargs={"max_single_segment_time": 1000},
            disable_update=True
        )
        
        self.asr_model_online = AutoModel(
            model="paraformer-large-zh-yue-en-onnx-online-dengcunqin-20240208",
            model_revision="v2.0.4",
            punc_model='ct-punc-c', punc_model_revision="v2.0.4",
            spk_model="cam++", spk_model_revision="v2.0.2",
            disable_update=True
        )

        # self.asr_model_online = AutoModel(
        #     model="paraformer-zh-streaming", # 使用非流式模型以获得更高准确率
        #     # 如果有GPU, 开启下一行
        #     # device="cuda:0"
        # )

        self.asr_model_offline = pipeline(
            task=Tasks.auto_speech_recognition,
            model='iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch',model_revision="v2.0.4",
            punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',punc_model_revision="v2.0.3",
            disable_update=True
        )
        
        self.audio_buffer = bytearray()
        print("为一个新连接创建了 FunASR VAD+ASR Session。")

    def _resample_audio(self, pcm_data_int16):
        """重采样到 16kHz，并转换为 float32"""
        """
        将接收到的 int16 音频数据重采样并转换为模型期望的 float32 格式。
        """
        num_samples = int(len(pcm_data_int16) * MODEL_SAMPLE_RATE / CLIENT_SAMPLE_RATE)

        waveform = resample(pcm_data_int16, num_samples)
        waveform = waveform.astype(np.float32)
        return waveform

    async def process_audio(self, binary_data):
        """
        接收音频流，送入VAD模型进行实时断句。
        """
        self.audio_buffer.extend(binary_data)
        
        waveform_int16_copy = np.frombuffer(self.audio_buffer, dtype=np.int16).copy()
        resampled_waveform = self._resample_audio(waveform_int16_copy)

        try:
            loop = asyncio.get_event_loop()
            # VAD 模型期望输入 (nsamples,) 的一维数组
            vad_results = await loop.run_in_executor(None, self.vad_model.generate, resampled_waveform)
            
            print(f"+++++++++++++++++ {vad_results}")
            if vad_results and vad_results[-1] and vad_results[-1].get('value') and  vad_results[-1].get('value')[-1][1] < len(resampled_waveform) / MODEL_SAMPLE_RATE * 1000 - 300: # 假设最后一段静音超过300ms
                # 最后一个检测到的语音片段已经完整结束
                last_segment = vad_results[-1]["value"][-1]
                start_sample = int(last_segment[0] / 1000 * MODEL_SAMPLE_RATE)
                end_sample = int(last_segment[1] / 1000 * MODEL_SAMPLE_RATE)
                
                # 切出完整的语音片段
                speech_segment = resampled_waveform[start_sample:end_sample]
                
                print(f"VAD 检测到一个完整语音片段，时长: {(end_sample-start_sample)/MODEL_SAMPLE_RATE:.2f}s")
                
                # 将这个片段送入 ASR 模型进行识别
                await self.recognize_segment_online(speech_segment)

                await self.recognize_segment_offline(speech_segment)

                # 从缓冲区移除已处理的音频部分, 计算需要移除的原始字节数
                bytes_to_remove = end_sample * (CLIENT_SAMPLE_RATE // MODEL_SAMPLE_RATE) * 2
                self.audio_buffer = self.audio_buffer[bytes_to_remove:]
        except Exception as e:
            logging.error(f"VAD 或 ASR 处理时出错: {e}", exc_info=True)

    async def recognize_segment_online(self, speech_segment_float32):
        """
        对一个完整的语音片段进行识别并发送最终结果，在线模型
        """
        if len(speech_segment_float32) < 100: # 忽略太短的片段
            return
            
        try:
            loop = asyncio.get_event_loop()
            # ASR 模型期望输入 (nsamples,) 的一维数组
            asr_results = await loop.run_in_executor(None, self.asr_model_online.generate, speech_segment_float32)
            
            print(f"在线模型识别结果: {asr_results}")
            if asr_results and asr_results[0].get("text"):
                text = asr_results[0]["text"]
                # translateText = translate(text)
                if not self.ws.closed:
                    await self.ws.send_json({"text": text, "type": "final"})
        except Exception as e:
            print(f"ASR 在线模型识别时出错: {e}")

    async def recognize_segment_offline(self, speech_segment_float32):
        """
        对一个完整的语音片段进行识别并发送最终结果。离线模型
        """
        if len(speech_segment_float32) < 100: # 忽略太短的片段
            return
            
        try:
            loop = asyncio.get_event_loop()
            # ASR 模型期望输入 (nsamples,) 的一维数组
            asr_results = await loop.run_in_executor(None, self.asr_model_offline, speech_segment_float32)
            
            print(f"离线模型识别结果: {asr_results}")
            if asr_results and asr_results[0].get("text"):
                text = asr_results[0]["text"]
                if not self.ws.closed:
                    await self.ws.send_json({"text": text, "type": "final"})
        except Exception as e:
            print(f"ASR 离线模型识别时出错: {e}")

async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    print(f'WebSocket connection established from {request.remote}')

    session = FunASR_VAD_Session(ws)
    
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                await session.process_audio(msg.data)
    except Exception as e:
        print(f"处理 WebSocket 消息时发生未知错误: {e}")
    finally:
        print(f'WebSocket connection closed for {request.remote}')

    return ws

if __name__ == "__main__":
    app = web.Application()
    app.router.add_get('/ws', websocket_handler)
    port = 8080

    print(f"将监听 ws://0.0.0.0:{port}/ws")
    
    web.run_app(app, host="0.0.0.0", port=port)