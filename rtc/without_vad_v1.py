import asyncio
import logging
import numpy as np
import os
from functools import partial

from aiohttp import web
from funasr import AutoModel
from scipy.signal import resample

# --- 全局配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

CLIENT_SAMPLE_RATE = 48000
MODEL_SAMPLE_RATE = 16000
CHUNK_STRIDE = 10 * 960  # 600ms in samples @ 16kHz
ENCODER_CHUNK_LOOK_BACK = 4
DECODER_CHUNK_LOOK_BACK = 1

class FunASRSession:
    """
    管理单个 WebSocket 连接的 FunASR 流式识别会话 (优化版)。
    """
    def __init__(self, ws):
        self.ws = ws
        # 简化模型初始化，让 AutoModel 自动加载依赖
        self.model = AutoModel(
            model="paraformer-zh-streaming",
            model_revision="v2.0.4",
            # vad_kwargs 用于微调内置VAD的行为
            vad_kwargs={"max_single_segment_time": 30000},
            # device="cuda:0" # 如果有GPU
        )
        self.cache = {}
        # 【优化】使用一个 float32 缓冲区存储已处理的音频
        self.processed_buffer = np.array([], dtype=np.float32)
        self.total_samples_fed_to_model = 0
        logging.info("为一个新连接创建了 FunASR Session (优化版)。")

    def _preprocess_chunk(self, pcm_data_int16):
        """
        【优化】只对新接收到的 int16 数据块进行预处理。
        """
        # 1. 转换为 float32 范围 [-1.0, 1.0]
        waveform_float = pcm_data_int16.astype(np.float32) / 32768.0
        
        # 2. 如果需要，进行重采样
        if CLIENT_SAMPLE_RATE != MODEL_SAMPLE_RATE:
            try:
                import librosa
                # resample 在 librosa 0.10+ 中替代了 resample
                resampled_float = librosa.resample(y=waveform_float, orig_sr=CLIENT_SAMPLE_RATE, target_sr=MODEL_SAMPLE_RATE)
            except ImportError:
                logging.warning("librosa 未安装，无法重采样。假设采样率匹配。")
                resampled_float = waveform_float
            except Exception as e:
                logging.error(f"重采样出错: {e}")
                return np.array([], dtype=np.float32) # 返回空数组
        else:
            resampled_float = waveform_float

        return resampled_float.astype(np.float32)

    async def process_audio(self, binary_data):
        """
        【优化】高效处理新数据块并追加到处理缓冲区。
        """
        # 1. 将新数据块转换为 NumPy 数组
        new_chunk_int16 = np.frombuffer(binary_data, dtype=np.int16)
        
        # 2. 只对新数据块进行预处理
        processed_chunk_float32 = self._preprocess_chunk(new_chunk_int16)
        
        # 3. 将处理好的块追加到缓冲区
        self.processed_buffer = np.concatenate([self.processed_buffer, processed_chunk_float32])
        
        # 4. 检查是否有足够的完整 chunk 可以送入模型
        num_chunks_to_process = (len(self.processed_buffer) - self.total_samples_fed_to_model) // CHUNK_STRIDE
        
        if num_chunks_to_process > 0:
            end_pos = self.total_samples_fed_to_model + num_chunks_to_process * CHUNK_STRIDE
            chunk_for_model = self.processed_buffer[self.total_samples_fed_to_model:end_pos]
            self.total_samples_fed_to_model = end_pos
            
            try:
                loop = asyncio.get_event_loop()
                # 【修复】增加 batch 维度
                chunk_batched = np.expand_dims(chunk_for_model, axis=0)
                
                generate_with_args = partial(
                    self.model.generate,
                    input=chunk_batched,
                    cache=self.cache,
                    is_final=False, # 【修复】必须传入 is_final
                    encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
                    decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK
                )
                
                res = await loop.run_in_executor(None, generate_with_args)

                print(f"中间结果: {res}")
                if res and res[0].get("text"):
                    await self.send_result(res[0]["text"], "intermediate")
                
            except Exception as e:
                logging.error(f"FunASR pipeline 执行出错: {e}", exc_info=True)

    async def finalize_recognition(self):
        """
        处理所有剩余的音频数据。
        """
        logging.info("正在处理剩余音频...")
        remaining_chunk = self.processed_buffer[self.total_samples_fed_to_model:]
        
        if len(remaining_chunk) > 0:
            try:
                loop = asyncio.get_event_loop()
                # 【修复】增加 padding
                padded_chunk = self._pad_last_chunk(remaining_chunk)
                chunk_batched = np.expand_dims(padded_chunk, axis=0)
                
                generate_final_with_args = partial(
                    self.model.generate,
                    input=chunk_batched,
                    cache=self.cache,
                    is_final=True, # 【修复】必须传入 is_final
                    encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
                    decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK
                )

                res = await loop.run_in_executor(None, generate_final_with_args)
                
                print(f"最终结果: {res}")
                if res and res[0].get("text"):
                    await self.send_result(res[0]["text"], "final")
            except Exception as e:
                logging.error(f"最终识别时出错: {e}", exc_info=True)

    def _pad_last_chunk(self, chunk):
        """对最后一块音频进行填充，确保长度是 CHUNK_STRIDE 的整数倍"""
        required_len = ((len(chunk) - 1) // CHUNK_STRIDE + 1) * CHUNK_STRIDE
        if len(chunk) < required_len:
            padding = np.zeros(required_len - len(chunk), dtype=chunk.dtype)
            return np.concatenate([chunk, padding])
        return chunk
        
    async def send_result(self, text, msg_type):
        """封装发送逻辑"""
        logging.info(f"发送 {msg_type} 结果: {text}")
        if not self.ws.closed:
            await self.ws.send_json({"text": text, "type": msg_type})

async def websocket_handler(request):
    # ... (此函数不变) ...
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    session = FunASRSession(ws)
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                await session.process_audio(msg.data)
    finally:
        logging.info(f'WebSocket 连接关闭 for {request.remote}')
        await session.finalize_recognition()
    return ws

if __name__ == "__main__":
    # ... (此函数不变) ...
    app = web.Application()
    app.router.add_get('/ws', websocket_handler)
    web.run_app(app, host="0.0.0.0", port=8080)