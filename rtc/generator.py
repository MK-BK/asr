import asyncio
import websockets
import json
import numpy as np
import time
import logging
import torch
import librosa  # 明确依赖 librosa 进行重采样
from funasr import AutoModel
import concurrent.futures
from typing import List, Dict
import os

# --- 全局配置 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 定义采样率
# 前端应尽可能发送16kHz，但后端有重采样逻辑以保证兼容性
CLIENT_SAMPLE_RATE = 16000
MODEL_SAMPLE_RATE = 16000
# 定义VAD处理的块大小（毫秒）
VAD_CHUNK_DURATION_MS = 600

class ModelManager:
    """模型管理器 - 负责加载和管理所有ASR相关模型"""
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.vad_model = None
        self.asr_online_model = None
        self.asr_offline_model = None
        self.punc_model = None
        # 使用线程池执行计算密集型任务
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=os.cpu_count() or 1)


    async def load_models(self):
        """异步加载所有模型以避免阻塞主线程"""
        print(f"开始在设备 '{self.device}' 上加载模型...")
        loop = asyncio.get_event_loop()
        
        try:
            # 加载 VAD 模型
            print("加载VAD模型...")
            self.vad_model = await loop.run_in_executor(
                self.executor,
                lambda: AutoModel(model="fsmn-vad", device="cpu")
            )
            
            # 加载在线 ASR 模型
            print("加载在线ASR模型...")
            self.asr_online_model = await loop.run_in_executor(
                self.executor,
                lambda: AutoModel(model="paraformer-zh-streaming", device=self.device)
            )
            
            # 加载离线 ASR 模型
            print("加载离线ASR模型...")
            self.asr_offline_model = await loop.run_in_executor(
                self.executor,
                lambda: AutoModel(model="paraformer-zh", device=self.device)
            )
            
            # 加载标点模型
            print("加载标点预测模型...")
            self.punc_model = await loop.run_in_executor(
                self.executor,
                lambda: AutoModel(model="ct-punc", device="cpu")
            )
            print("所有模型加载完成!")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}", exc_info=True)
            raise
            
    async def run_inference(self, model, audio_data, **kwargs):
        """通用的推理函数"""
        if model is None:
            raise RuntimeError("模型尚未加载")
        
        loop = asyncio.get_event_loop()
        
        def _inference():
            # 确保输入是 float32 的 NumPy 数组
            if audio_data.dtype in [np.int16, np.int32]:
                 audio_float = audio_data.astype(np.float32) / 32768.0
            else:
                 audio_float = audio_data

            return model.generate(input=audio_float, **kwargs)

        return await loop.run_in_executor(self.executor, _inference)


class RealtimeASRProcessor:
    """为每个WebSocket连接管理完整的实时识别流程"""
    
    def __init__(self, model_manager: ModelManager, websocket):
        self.model_manager = model_manager
        self.websocket = websocket
        
        # 使用 bytearray 存储原始16kHz, int16的音频数据
        self.audio_buffer = bytearray()
        self.vad_chunk_size_bytes = int(MODEL_SAMPLE_RATE * (VAD_CHUNK_DURATION_MS / 1000) * 2) # *2 for int16

        # 状态管理
        self.is_processing = False
        self.is_speech_active = False
        self.current_speech_segment = bytearray()
        self.online_asr_cache = {}
        self.last_online_text = ""
        self.silence_chunks_count = 0
        self.send_queue = asyncio.Queue()

    async def sender_loop(self):
        """一个独立的协程，专门负责从队列中取消息并发送"""
        print("发送者循环已启动")
        message = await self.send_queue.get()
        if not self.websocket.closed:
            await self.websocket.send(message)
        self.send_queue.task_done()
        
        # while self.is_processing:
        #     try:
        #         message = await self.send_queue.get()
        #         if not self.websocket.closed:
        #             await self.websocket.send(message)
        #         self.send_queue.task_done()
        #     except asyncio.CancelledError:
        #         break
        #     except Exception as e:
        #         print(f"发送消息时出错: {e}")
        #         break
        print("发送者循环已停止")


    def add_audio_data(self, data: bytes):
        """从WebSocket接收二进制音频数据并放入缓冲区"""
        self.audio_buffer.extend(data)

    async def process_loop(self):
        """主处理循环，持续运行直到被取消"""
        self.is_processing = True
        print("音频处理循环已启动")

        while self.is_processing:
            if len(self.audio_buffer) < self.vad_chunk_size_bytes:
                await asyncio.sleep(0.05)  # 等待更多数据
                continue

            # 1. 取出一个固定大小的块用于VAD分析
            chunk_bytes = self.audio_buffer[:self.vad_chunk_size_bytes]
            self.audio_buffer = self.audio_buffer[self.vad_chunk_size_bytes:]
            
            chunk_int16 = np.frombuffer(chunk_bytes, dtype=np.int16)

            # 2. VAD 推理
            try:
                vad_segments = await self.model_manager.run_inference(self.model_manager.vad_model, chunk_int16)
                is_speech_chunk = vad_segments and len(vad_segments[0].get("value", [])) > 0
                print(f"++++++++++++++++++++ VAD 推理: {vad_segments}, {is_speech_chunk}")

            except Exception as e:
                logger.error(f"VAD推理失败: {e}")
                is_speech_chunk = False # 出错时默认为静音

            # 3. 根据VAD结果更新状态和处理逻辑
            energy = float(np.mean((chunk_int16.astype(np.float32)/32768.0)**2))
            
            if is_speech_chunk:
                self.silence_chunks_count = 0
                if not self.is_speech_active:
                    print("检测到语音开始")
                    self.is_speech_active = True
                    self.online_asr_cache = {} # 重置在线识别缓存
                    self.last_online_text = ""

                print("++++++++++++++++++++ run_online_asr start")

                self.current_speech_segment.extend(chunk_bytes)
                self.send_vad_event("speech_start", energy)
                await self.run_online_asr()

            else: # 静音块
                self.send_vad_event("silence", energy)
                if self.is_speech_active:
                    self.silence_chunks_count += 1
                    # 连续N个静音块后认为一句话结束
                    if self.silence_chunks_count >= 2: # 2 * 600ms = 1.2s
                        print("检测到语音结束，开始离线处理")
                        self.is_speech_active = False
                        self.silence_chunks_count = 0
                        
                        segment_to_process = self.current_speech_segment
                        self.current_speech_segment = bytearray() # 立即清空，准备下一句
                        
                        if len(segment_to_process) > MODEL_SAMPLE_RATE * 0.2 * 2: # 忽略太短的片段
                            asyncio.create_task(self.run_offline_pipeline(segment_to_process))

    async def run_online_asr(self):
        """运行在线（实时）ASR"""
        print("++++++++++++++++++++ run_online_asr")

        if not self.current_speech_segment: return
        
        segment_int16 = np.frombuffer(self.current_speech_segment, dtype=np.int16)
        
        try:
            res = await self.model_manager.run_inference(
                self.model_manager.asr_online_model,
                segment_int16,
                cache=self.online_asr_cache
            )

            print(f"++++++++++++++++++++ ASR Online: {res}")
            
            text = res[0].get("text", "")
            if text and text != self.last_online_text:
                self.last_online_text = text
                self.send_realtime_result(text)

        except Exception as e:
            logger.error(f"在线ASR推理失败: {e}")

    async def run_offline_pipeline(self, audio_bytes: bytearray):
        """运行离线（修正）ASR流程"""
        segment_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
        
        try:
            # 1. 离线ASR
            res_offline = await self.model_manager.run_inference(
                self.model_manager.asr_offline_model,
                segment_int16
            )
            offline_text = res_offline[0].get("text", "")
            if not offline_text: return
            
            # 2. 标点预测
            punc_text = offline_text # 默认值
            res_punc = await self.model_manager.run_inference(
                self.model_manager.punc_model,
                offline_text
            )
            punc_text = res_punc[0].get("text", offline_text)

            self.send_final_result(punc_text, {
                "offline_asr": offline_text,
                "punctuation": punc_text,
                "normalization": punc_text # 此处可添加ITN
            })

        except Exception as e:
            logger.error(f"离线处理流程失败: {e}")

    async def send_vad_event(self, event, energy):
        if not self.websocket.closed:
            message = json.dumps({"type": "vad_event", "data": {"event": event, "energy": energy}})
            await self.send_queue.put(message)
    
    async def send_realtime_result(self, text):
        if not self.websocket.closed:
            message = json.dumps({"type": "realtime_result", "data": {"text": text}})
            await self.send_queue.put(message)

    async def send_final_result(self, text, stages):
        if not self.websocket.closed:
            message = json.dumps({"type": "final_result", "data": {"text": text, "pipeline_stages": stages}})
            await self.send_queue.put(message)

    def stop(self):
        self.is_processing = False
        print("音频处理循环已请求停止")


async def handle_websocket(websocket):
    print(f"新的WebSocket连接: {websocket.remote_address}")
    global model_manager
    processor = RealtimeASRProcessor(model_manager, websocket)
    process_task = asyncio.create_task(processor.process_loop())
    sender_task = asyncio.create_task(processor.sender_loop())

    try:
        async for message in websocket:
            if isinstance(message, str):
                data = json.loads(message)
                msg_type = data.get("type")
                if msg_type == "start_recognition":
                    print("收到 'start_recognition' 信号")
                elif msg_type == "stop_recognition":
                    print("收到 'stop_recognition' 信号, 连接将关闭")
                    break
            elif isinstance(message, bytes):
                processor.add_audio_data(message)

    except websockets.exceptions.ConnectionClosed:
        print(f"WebSocket连接已由客户端关闭: {websocket.remote_address}")
    finally:
        processor.stop()
        process_task.cancel()
        sender_task.cancel()
        await asyncio.gather(process_task, sender_task, return_exceptions=True)


async def main():
    """主函数，负责初始化和启动服务"""
    global model_manager
    print("初始化FunASR实时语音识别服务器...")
    
    model_manager = ModelManager()
    await model_manager.load_models()
    
    print("启动WebSocket服务器...")
    server = await websockets.serve(
        handle_websocket,
        "0.0.0.0",
        8765,
        ping_interval=None # 在高流量时禁用自动ping以减少开销
    )
    
    print(f"服务器已启动，监听 ws://0.0.0.0:8765")
    await server.wait_closed()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("服务器被手动停止")