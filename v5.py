from funasr import FunASRPipeline
import numpy as np
import soundfile
import sys

# 初始化流式 Pipeline
# device="cpu" or "cuda:0"
pipeline = FunASRPipeline(model="paraformer-zh-streaming", device="cpu")

# 模拟音频流 (每次送入一小块)
chunk_size = int(16000 * 0.2) # 200ms 的音频块
full_audio = np.random.randn(16000 * 5).astype(np.float32) # 5秒的模拟音频

# 维护一个解码状态 (cache)
cache = {}


speech, sample_rate = soundfile.read("resources/output_audio_1_min.wav")
speech = np.mean(speech, axis=1)  
speech = speech.astype(np.float32)

print("--- 开始模拟流式识别 ---")

# 逐块处理音频
for i in range(0, len(speech), chunk_size):
    chunk_audio = full_audio[i : i + chunk_size]
    
    # --- 核心调用 ---
    # 传入 is_final=False，表示音频流尚未结束
    result = pipeline(input=chunk_audio, cache=cache, is_final=False)

    print(f"++++++++++++ {result}")
    # FunASRPipeline 的输出结果是一个列表，包含更详细的信息
    if result and result[0].get("text"):
        # 实时打印中间结果
        # 使用 \r 回到行首，实现动态更新
        sys.stdout.write('\r' + f"中间结果: {result[0]['text']}")
        sys.stdout.flush()

# --- 处理最后一块音频 ---
# 当音频流结束时，调用一次 is_final=True
# 这会触发模型的最终处理，并清空内部状态
final_result = pipeline(input=np.zeros(chunk_size, dtype=np.float32), cache=cache, is_final=True)

sys.stdout.write('\n') # 换行
if final_result and final_result[0].get("text"):
    print(f"【最终结果】: {final_result[0]['text']}")

print("--- 流式识别结束 ---")