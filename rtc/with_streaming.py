import pyaudio
import numpy as np
import time
from funasr import AutoModel

# --- 1. 初始化模型 ---
print("正在初始化 FunASR 流式模型...")
try:
    # 使用一体化流式模型
    model = AutoModel(
        model="paraformer-zh-streaming",
        model_revision="v2.0.4",
        # device="cuda:0" # 如果有GPU
    )
    print("模型初始化完成。")
except Exception as e:
    print(f"模型初始化失败: {e}")
    exit()

# --- 2. 配置音频参数 ---
MODEL_SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 400  # 每次读取的块时长（毫秒）
CHUNK_SAMPLES = int(MODEL_SAMPLE_RATE * CHUNK_DURATION_MS / 1000) # 3200个采样点

# --- 3. 初始化音频采集 (pyaudio) ---
mic = pyaudio.PyAudio()
stream = mic.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=MODEL_SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK_SAMPLES)

print("\n" + "="*50)
print("麦克风已启动，请开始说话...")
print("程序将实时识别您的语音，并在您停顿后输出最终结果。")
print("按 Ctrl+C 停止程序。")
print("="*50 + "\n")

# --- 4. 初始化状态和缓冲区 ---
cache = {}                # 模型需要的缓存
audio_buffer = []         # 用于累积当前会话的完整音频
last_final_text = ""      # 上一句已确认的最终文本
current_hypothesis = ""   # 当前句子的最新识别结果（草稿）
full_text = ""            # 所有已确认的文本总和
chunk_size = 200

try:
    while True:
        # a. 从麦克风读取一个音频块
        data_bytes = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
        
        # b. 预处理音频块
        waveform_int16 = np.frombuffer(data_bytes, dtype=np.int16)
        waveform_float32 = waveform_int16.astype(np.float32) / 32768.0
        
        # c. 将新块追加到总缓冲区
        audio_buffer.append(waveform_float32)
        full_waveform = np.concatenate(audio_buffer)

        # d. 将当前累积的完整音频送入模型
        #    需要增加 batch 维度
        try:
            res = model.generate(
                input=full_waveform, # 送入当前为止的全部音频
                cache=cache,
                is_final=False # 始终使用 is_final=False
                chunk_size=chunk_size
            )
        except Exception as e:
            print(f"模型推理时发生错误: {e}")
            continue # 忽略这个错误，继续下一轮
            

        print(f"+++++++++++++++ {res}\n")
        # if res and res[0].get("text"):
        #     new_hypothesis = res[0]["text"]
            
        #     # e. 【核心断句逻辑】
        #     # 如果新的识别假设不再以旧的假设开头，说明一句话结束了
        #     if current_hypothesis and not new_hypothesis.startswith(current_hypothesis):
        #         # 那么，旧的 current_hypothesis 就是一句完整的话
        #         final_sentence = current_hypothesis
                
        #         # 打印最终结果
        #         print(f"\n[FINAL]: {final_sentence}")
                
        #         # 更新总文本
        #         full_text += final_sentence + " "
                
        #         # 重置状态，为新句子做准备
        #         # 注意：新的假设可能包含下一句话的开头
        #         # 我们需要找到重叠的部分
        #         # 这是一个简化的处理，直接用新的假设
        #         current_hypothesis = new_hypothesis
        #     else:
        #         current_hypothesis = new_hypothesis
            
        #     # f. 实时打印中间结果
        #     # 使用 ANSI escape code 清除当前行并重新打印
        #     print(f"[REALTIME]: {full_text}{current_hypothesis}", end='\r')

except KeyboardInterrupt:
    print("\n程序被用户停止。")
    # 在结束时，将最后一句未确认的话作为最终结果
    if current_hypothesis:
        print(f"\n[FINAL]: {current_hypothesis}")
        full_text += current_hypothesis
    print("\n--- 最终识别全文 ---")
    print(full_text)

finally:
    # 清理资源
    if 'stream' in locals() and stream.is_active():
        stream.stop_stream()
        stream.close()
    if 'mic' in locals():
        mic.terminate()
    print("\n音频流已关闭。")