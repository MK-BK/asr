import pyaudio
import numpy as np
import collections
import sys
import threading
import queue
import time  # ### 新增 ###：用于计时

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from collections import deque
import torch

# --- 模型加载部分 (保持不变) ---
try:
    silero_model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                         model='silero_vad',
                                         force_reload=False,
                                         onnx=False)
except Exception as e:
    print(f"加载模型失败: {e}")
    exit()

def is_speech_silero(frame_bytes, model, sample_rate=16000):
    audio_int16 = np.frombuffer(frame_bytes, dtype=np.int16)
    audio_float32 = audio_int16.astype(np.float32) / 32768.0
    audio_tensor = torch.from_numpy(audio_float32)
    speech_prob = model(audio_tensor, sample_rate).item()
    return speech_prob

# --- 全局资源 (保持不变) ---
audio_queue = queue.Queue()
stop_event = threading.Event()

# --- ASR 模型初始化 (保持不变) ---
print("正在初始化ASR模型...")
try:
    asr_model_offline = pipeline(
        task=Tasks.auto_speech_recognition,
        model='iic/speech_paraformer-large-vad-punc-spk_asr_nat-zh-cn', model_revision="master",
        punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', punc_model_revision="v2.0.3",
        spk_model="iic/speech_campplus_sv_zh-cn_16k-common", spk_model_revision="v2.0.2",
        disable_pbar=True,
        disable_update=True
    )
    print("ASR模型初始化完成。")
except Exception as e:
    print(f"模型初始化失败: {e}")
    exit()

# --- 配置音频和VAD参数 (有修改) ---
MODEL_SAMPLE_RATE = 16000
# FRAME_DURATION_MS = 30 # Silero VAD 推荐使用 30ms 的帧
# CHUNK_SAMPLES = int(MODEL_SAMPLE_RATE * FRAME_DURATION_MS / 1000)

CHUNK_SAMPLES = 512
SILERO_THRESHOLD = 0.4  # 语音概率的判断阈值，高于此值认为是语音

# ### 新增/修改 ###：VAD 状态机高级参数
START_SPEECH_THRESHOLD = 0.8  # 启动阈值：缓冲区中语音帧比例达到80%则开始
END_AVG_PROB_THRESHOLD = 0.35 # 结束阈值1：缓冲区平均概率低于35%则结束
MAX_SILENCE_DURATION_S = 0.5  # 结束阈值2：绝对静音时长超过1秒则结束
BUFFER_FRAME_COUNT = 20       # 缓冲区大小，15帧 * 30ms/帧 = 450ms 窗口

# --- 音频采集线程 (保持不变) ---
def audio_capture_thread():
    mic = None
    stream = None
    try:
        mic = pyaudio.PyAudio()
        stream = mic.open(format=pyaudio.paInt16,
                            channels=1,
                            rate=MODEL_SAMPLE_RATE,
                            input=True,
                            frames_per_buffer=CHUNK_SAMPLES)
        print("\n" + "="*50)
        print("麦克风已启动，请开始说话...")
        print("按 Ctrl+C 停止程序。")
        print("="*50 + "\n")
        while not stop_event.is_set():
            try:
                frame_bytes = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
                audio_queue.put(frame_bytes)
            except IOError as e:
                print(f"音频读取错误: {e}")
                stop_event.wait(0.1)
    except Exception as e:
        print(f"音频采集线程出现异常: {e}")
    finally:
        print("音频采集线程正在停止...")
        if stream:
            stream.stop_stream()
            stream.close()
        if mic:
            mic.terminate()
        print("音频采集线程已停止。")

# --- 主处理循环 (核心修改部分) ---
def main_processing_loop():
    triggered = False
    voiced_frames = []
    
    # ### 新增/修改 ###：为新逻辑初始化变量
    # 用于“开始说话”判断的缓冲区
    start_ring_buffer = deque(maxlen=BUFFER_FRAME_COUNT)
    # 用于“结束说话”判断的概率缓冲区
    end_ring_buffer_probs = deque(maxlen=10)
    # 用于“绝对静音时长”判断的计时器
    silence_started_at = None

    while not stop_event.is_set():
        try:
            frame_bytes = audio_queue.get(timeout=0.1) # 使用timeout以便能检查stop_event
            
            speech_prob = is_speech_silero(frame_bytes, silero_model)
            is_speech = speech_prob >= SILERO_THRESHOLD
            
            # 调试输出
            sys.stdout.write(f'{"%.2f" % speech_prob} ' if is_speech else f'({"%.2f" % speech_prob}) ')
            sys.stdout.flush()

            # ### 修改 ###：全新的 VAD 状态机逻辑
            if not triggered:
                start_ring_buffer.append((frame_bytes,is_speech))
                # num_voiced = sum(start_ring_buffer)
                num_voiced = len([f for f, speech in start_ring_buffer if speech])
                
                # 开始条件：缓冲区中语音帧比例超过阈值
                if num_voiced > START_SPEECH_THRESHOLD * start_ring_buffer.maxlen:
                    triggered = True
                    sys.stdout.write('+(start)')
                    sys.stdout.flush()
                    
                    for f, s in start_ring_buffer:
                        voiced_frames.append(f)

                    start_ring_buffer.clear()

                    # 重置结束逻辑的变量
                    end_ring_buffer_probs.clear()
                    silence_started_at = None
            else:
                # 处于正在说话的状态
                voiced_frames.append(frame_bytes)
                end_ring_buffer_probs.append(speech_prob)
                
                # --- 结束条件判断 ---
                should_end_speech = False

                # 条件1: 基于平均语音概率
                if len(end_ring_buffer_probs) == end_ring_buffer_probs.maxlen:
                    avg_prob = np.mean(list(end_ring_buffer_probs))
                    if avg_prob < END_AVG_PROB_THRESHOLD:
                        sys.stdout.write('-(end by low prob)')
                        should_end_speech = True

                # 条件2: 基于绝对静音时长
                if not is_speech:
                    if silence_started_at is None:
                        silence_started_at = time.time()
                    
                    if time.time() - silence_started_at > MAX_SILENCE_DURATION_S:
                        sys.stdout.write('-(end by timeout)')
                        should_end_speech = True
                else:
                    # 如果又检测到语音，重置静音计时器
                    silence_started_at = None
                
                # 如果满足任一结束条件
                if should_end_speech:
                    sys.stdout.write('\n')
                    sys.stdout.flush()
                    triggered = False
                    
                    # d. 拼接并送入ASR模型
                    full_sentence_bytes = b''.join(voiced_frames)
                    
                    # 清理，为下一句话做准备
                    voiced_frames = []
                    start_ring_buffer.clear()
                    end_ring_buffer_probs.clear()
                    
                    print("\n一句话结束，开始识别...")
                    waveform_int16 = np.frombuffer(full_sentence_bytes, dtype=np.int16)
                    waveform_float32 = waveform_int16.astype(np.float32) / 32768.0

                    try:
                        asr_results = asr_model_offline(waveform_float32)
                        print(f"+++++++++++++++++ {asr_results}")
                        if asr_results and asr_results[0].get("text"):
                            print(f"识别结果: {rich_transcription_postprocess(asr_results[0]['text'])}\n")
                        else:
                            print("识别失败或无结果。\n")
                    except Exception as e:
                        print(f"ASR 推理失败: {e}\n")

        except queue.Empty:
            # 如果队列是空的，不做任何事，继续循环，这允许我们检查stop_event
            continue
        except Exception as e:
            print(f"主处理循环发生错误: {e}")
            break

# --- 程序入口和线程管理 (保持不变) ---
if __name__ == '__main__':
    capture_thread = threading.Thread(target=audio_capture_thread)
    capture_thread.daemon = True
    capture_thread.start()

    try:
        main_processing_loop()
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在停止程序...")
    finally:
        stop_event.set()
        print("程序已完全停止。")