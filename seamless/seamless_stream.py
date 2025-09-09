from seamless_communication.inference import Translator
import pyaudio
import numpy as np

# ----------------------
# 1. 初始化模型（支持流式）
# ----------------------
translator = Translator(
    model_name_or_path="facebook/seamless-streaming",
    # vocoder_name_or_path="facebook/hifigan-v1",  # 语音合成器（如需输出语音）
    device="cuda:0" if torch.cuda.is_available() else "cpu"
)

# ----------------------
# 2. 麦克风实时音频输入
# ----------------------
class MicrophoneStream:
    def __init__(self, sample_rate=16000, chunk_size=1024):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.pa = pyaudio.PyAudio()
        self.stream = self.pa.open(
            format=pyaudio.paFloat32, channels=1, rate=sample_rate,
            input=True, frames_per_buffer=chunk_size
        )
    def __iter__(self): return self
    def __next__(self):
        return np.frombuffer(self.stream.read(self.chunk_size), dtype=np.float32)
    def close(self):
        self.stream.stop_stream(), self.stream.close(), self.pa.terminate()

stream = MicrophoneStream(sample_rate=16000)

# ----------------------
# 3. 实时流式语音转文本（例如：中文→中文转写）
# ----------------------
try:
    print("开始实时语音转写（按 Ctrl+C 停止）...")
    # 配置任务：语音→文本（ASR），源语言中文（"cmn"）
    for audio_chunk in stream:
        # 模型推理（流式处理）
        text_output, _ = translator.predict(
            audio_chunk,  # 音频块
            "asr",  # 任务类型：asr（语音转文本）/ ast（语音翻译）
            src_lang="eng",  # 源语言：中文（cmn）、英文（eng）等
            tgt_lang="cmn",  # 目标语言（转写时与源语言相同）
            stream=True  # 启用流式处理
        )
        if text_output:
            print(f"实时转写: {text_output}", end="\r")  # 动态更新输出
except KeyboardInterrupt:
    print("\n程序终止")
finally:
    stream.close()