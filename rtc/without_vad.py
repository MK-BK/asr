import asyncio
import numpy as np
from functools import partial
from aiohttp import web
from funasr import AutoModel
from scipy.signal import resample

CLIENT_SAMPLE_RATE = 48000
MODEL_SAMPLE_RATE = 16000

CHUNK_SIZE = [5, 10, 5] 
ENCODER_CHUNK_LOOK_BACK = 4
DECODER_CHUNK_LOOK_BACK = 1
CHUNK_STRIDE = CHUNK_SIZE[1] * 960 

class FunASRSession:
    """
    管理单个 WebSocket 连接的 FunASR 流式识别会话。
    """
    def __init__(self, ws):
        self.ws = ws
        self.model = AutoModel(
            model="paraformer-zh-streaming", model_revision="v2.0.4",
            vad_model='fsmn-vad', vad_model_revision="v2.0.4",
            punc_model='ct-punc-c', punc_model_revision="v2.0.4",
            spk_model="cam++", spk_model_revision="v2.0.2",
            disable_update=True,
            vad_kwargs={"chunk_size": 500, "merge_vad": True},
        )
        self.cache = {}
        self.audio_buffer = bytearray()
        self.total_samples_processed = 0
        print("为一个新连接创建了 FunASR Session。")

    def _preprocess_audio(self, pcm_data_int16):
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
        接收来自前端的二进制音频数据块，进行缓冲和流式识别。
        """
        self.audio_buffer.extend(binary_data)
        
        # 创建数据副本以保证异步安全
        waveform_int16_copy = np.frombuffer(self.audio_buffer, dtype=np.int16).copy()
        
        # 预处理：重采样并转为 float32
        processed_waveform = self._preprocess_audio(waveform_int16_copy)

        try:
            loop = asyncio.get_event_loop()
            generate_with_args = partial(
                self.model.generate,
                input=processed_waveform,
                # cache=self.cache,
                is_final=False,
                merge_vad=True,
                # is_streaming_input=True,
                # chunk_size=CHUNK_SIZE,
                encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
                decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK
            )

            res = await loop.run_in_executor(None, generate_with_args)
            print(f"中间识别结果: {res}")

            if res and res[0].get("text"):
                text = res[0]["text"]
                print(f"中间识别结果: {text}")
                if not self.ws.closed:
                    await self.ws.send_json({"text": text, "type": "intermediate"})

            # self.total_samples_processed = end_pos
        except Exception as e:
            print(f"FunASR pipeline 执行出错: {e}")
        
        # 计算当前有多少个完整的 chunk (步长) 可以处理
        # num_chunks_to_process = (len(processed_waveform) - self.total_samples_processed) // CHUNK_STRIDE
        
        # if num_chunks_to_process > 0:
        #     end_pos = self.total_samples_processed + num_chunks_to_process * CHUNK_STRIDE
        #     chunk_to_process = processed_waveform[self.total_samples_processed:end_pos]
            
        #     try:
        #         loop = asyncio.get_event_loop()
                
        #         generate_with_args = partial(
        #             self.model.generate,
        #             input=chunk_to_process,
        #             cache=self.cache,
        #             is_final=False,
        #             chunk_size=CHUNK_SIZE,
        #             encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
        #             decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK
        #         )

        #         res = await loop.run_in_executor(None, generate_with_args)
        #         print(f"中间识别结果: {res}")

        #         if res and res[0].get("text"):
        #             text = res[0]["text"]
        #             print(f"中间识别结果: {text}")
        #             if not self.ws.closed:
        #                 await self.ws.send_json({"text": text, "type": "intermediate"})

        #         self.total_samples_processed = end_pos

        #     except Exception as e:
        #         print(f"FunASR pipeline 执行出错: {e}", exc_info=True)


    async def finalize_recognition(self):
        """
        在连接关闭时，处理剩余的音频数据并获取最终结果。
        """
        print("正在处理剩余音频并获取最终结果...")
        waveform_int16_copy = np.frombuffer(self.audio_buffer, dtype=np.int16).copy()
        processed_waveform = self._preprocess_audio(waveform_int16_copy)

        remaining_chunk = processed_waveform[self.total_samples_processed:]
        
        if len(remaining_chunk) > 0:
            try:
                loop = asyncio.get_event_loop()
                chunk_batched = np.expand_dims(remaining_chunk, axis=0)
                
                generate_final_with_args = partial(
                    self.model.generate,
                    input=chunk_batched,
                    cache=self.cache,
                    is_final=True,
                    # chunk_size=CHUNK_SIZE,
                    encoder_chunk_look_back=ENCODER_CHUNK_LOOK_BACK,
                    decoder_chunk_look_back=DECODER_CHUNK_LOOK_BACK
                )

                res = await loop.run_in_executor(None, generate_final_with_args)
                
                if res and res[0].get("text"):
                    text = res[0]["text"]
                    print(f"最终识别结果: {text}")
                    if not self.ws.closed:
                        await self.ws.send_json({"text": text, "type": "final"})
            except Exception as e:
                print(f"最终识别时出错: {e}")

async def websocket_handler(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    print(f'WebSocket connection established from {request.remote}')
    session = FunASRSession(ws)
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY:
                await session.process_audio(msg.data)
    except Exception as e:
        print(f"处理 WebSocket 消息时发生未知错误: {e}")
    finally:
        print(f'WebSocket connection closed for {request.remote}')
        await session.finalize_recognition()
    return ws

if __name__ == "__main__":
    app = web.Application()
    app.router.add_get('/ws', websocket_handler)

    port = 8080
    print(f"FunASR 实时语音识别 WebSocket 服务已启动...,将监听 ws://0.0.0.0:{port}/ws")
    
    web.run_app(app, host="0.0.0.0", port=port)