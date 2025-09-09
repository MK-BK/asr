import asyncio
import logging
import numpy as np

from aiohttp import web
from funasr import AutoModel

from scipy.signal import resample

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks


CLIENT_SAMPLE_RATE = 48000
MODEL_SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2 


class FunASR_VAD_Session:
    """
    使用独立的 VAD 模型进行智能断句，并将完整句子送入 ASR 模型识别。
    """
    def __init__(self, ws):
        self.ws = ws
        
        # 1. 初始化 VAD 模型
        # VAD 模型在 CPU 上运行足够快
        # self.vad_model = AutoModel(
        #     model="fsmn-vad", model_revision="v2.0.4",
        #     vad_kwargs={"max_single_segment_time": 1000},
        #     disable_update=True
        # )
        
        # 2. 初始化 ASR 模型 (非流式模型更适合处理已切分的完整句子)
        self.asr_model = AutoModel(
            model="paraformer-zh-streaming", # 使用非流式模型以获得更高准确率
            # 如果有GPU, 开启下一行
            # device="cuda:0"
        )

        # self.asr_model = pipeline(
        #     task=Tasks.auto_speech_recognition,
        #     model='paraformer-zh-streaming',model_revision="v2.0.4",
        #     vad_model='iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', vad_model_revision="v2.0.4",
        #     punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',punc_model_revision="v2.0.3",
        #     disable_update=True
        # )
        
        self.audio_buffer = bytearray()
        logging.info("为一个新连接创建了 FunASR VAD+ASR Session。")

    def _resample_audio(self, pcm_data_int16):
        """重采样到 16kHz，并转换为 float32"""
        """
        将接收到的 int16 音频数据重采样并转换为模型期望的 float32 格式。
        """
        target_sample_rate = 16000
        num_samples = int(len(pcm_data_int16) * target_sample_rate / CLIENT_SAMPLE_RATE)


        waveform = resample(pcm_data_int16, num_samples)
        waveform = waveform.astype(np.float32)
        return waveform

    async def process_audio(self, binary_data):
        """
        接收音频流，送入VAD模型进行实时断句。
        """
        self.audio_buffer.extend(binary_data)

        total_bytes = len(self.audio_buffer)
        total_samples = total_bytes / BYTES_PER_SAMPLE

        if total_samples / CLIENT_SAMPLE_RATE >= 0.5:
            waveform_int16_copy = np.frombuffer(self.audio_buffer, dtype=np.int16)
            resampled_waveform = self._resample_audio(waveform_int16_copy)

            await self.recognize_segment(resampled_waveform)
            

            # try:
            #     loop = asyncio.get_event_loop()
            #     # VAD 模型通常很快，但为了安全起见，也放入 executor
            #     # VAD 模型期望输入 (nsamples,) 的一维数组
            #     vad_results = await loop.run_in_executor(None, self.vad_model.generate, resampled_waveform)
                
            #     print(f"+++++++++++++++++ {vad_results}")
            #     # vad_results 的格式通常是 [[start_ms, end_ms], [start_ms, end_ms], ...]
            #     if vad_results and vad_results[-1]['value'][-1][1] < len(resampled_waveform) / MODEL_SAMPLE_RATE * 1000 - 300: # 假设最后一段静音超过300ms
            #         # 最后一个检测到的语音片段已经完整结束
            #         last_segment = vad_results[-1]["value"][-1]
            #         start_sample = int(last_segment[0] / 1000 * MODEL_SAMPLE_RATE)
            #         end_sample = int(last_segment[1] / 1000 * MODEL_SAMPLE_RATE)
                    
            #         # 切出完整的语音片段
            #         speech_segment = resampled_waveform[start_sample:end_sample]
                    
            #         print(f"VAD 检测到一个完整语音片段，时长: {(end_sample-start_sample)/MODEL_SAMPLE_RATE:.2f}s")
                    
            #         # 将这个片段送入 ASR 模型进行识别
            #         await self.recognize_segment(speech_segment)
                    
            #         # 从缓冲区移除已处理的音频部分
            #         # 计算需要移除的原始字节数
            #         bytes_to_remove = end_sample * (CLIENT_SAMPLE_RATE // MODEL_SAMPLE_RATE) * 2
            #         self.audio_buffer = self.audio_buffer[bytes_to_remove:]
                    
            # except Exception as e:
            #     logging.error(f"VAD 或 ASR 处理时出错: {e}", exc_info=True)

    async def recognize_segment(self, speech_segment_float32):
        """
        对一个完整的语音片段进行识别并发送最终结果。
        """
        if len(speech_segment_float32) < 100: # 忽略太短的片段
            return
            
        try:
            loop = asyncio.get_event_loop()
            # ASR 模型期望输入 (nsamples,) 的一维数组
            asr_results = await loop.run_in_executor(None, self.asr_model, speech_segment_float32)
            
            print(f"+++++++++++++++++++++ {asr_results}")
            if asr_results and asr_results[0].get("text"):
                text = asr_results[0]["text"]
                logging.info(f"识别结果 (final): {text}")

                if not self.ws.closed:
                    await self.ws.send_json({"text": text, "type": "final"})
        except Exception as e:
            logging.error(f"ASR 模型识别时出错: {e}", exc_info=True)

async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    logging.info(f'WebSocket connection established from {request.remote}')

    session = FunASR_VAD_Session(ws)
    
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                await session.process_audio(msg.data)
    except Exception as e:
        logging.error(f"处理 WebSocket 消息时发生未知错误: {e}")
    finally:
        logging.info(f'WebSocket connection closed for {request.remote}')
        # 可以在这里添加对缓冲区最后剩余部分的处理逻辑
        # await session.finalize_recognition()

    return ws

# --- 主程序入口 ---
if __name__ == "__main__":
    app = web.Application()
    app.router.add_get('/ws', websocket_handler)
    port = 8080
    logging.info(f"FunASR 智能断句 ASR 服务已启动...")
    logging.info(f"将监听 ws://0.0.0.0:{port}/ws")
    
    web.run_app(app, host="0.0.0.0", port=port)