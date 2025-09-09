import pyaudio
import numpy as np
import collections
import sys
import webrtcvad
import threading
import queue

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from funasr.utils.postprocess_utils import rich_transcription_postprocess

from funasr import AutoModel


# --- 0. 全局共享资源和事件 ---
# 使用线程安全的队列来解耦音频采集和处理
audio_queue = queue.Queue()
# 使用 threading.Event 来优雅地停止子线程
stop_event = threading.Event()

# --- 1. 初始化模型 (在主线程中完成) ---
print("正在初始化ASR模型...")
try:
    # asr_model_offline = pipeline(
    #     task=Tasks.auto_speech_recognition,
    #     model='iic/speech_paraformer-large-vad-punc-spk_asr_nat-zh-cn', model_revision="master",
    #     vad_model='iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', vad_model_revision="v2.0.4",
    #     punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', punc_model_revision="v2.0.3",
    #     spk_model="iic/speech_campplus_sv_zh-cn_16k-common", spk_model_revision="v2.0.2"
    # )

    # asr_model_offline = AutoModel(
    #     model="paraformer",
    #     punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',
    #     spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
    #     disable_update=True
    # )

    # asr_model_offline = AutoModel(
    #     model="iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
    #     # punc_model='ct-punc',
    #     # spk_model="cam++",
    #     disable_update=True
    # )

    model_dir = "iic/SenseVoiceSmall"

    asr_model_offline = AutoModel(
        model=model_dir,
        trust_remote_code=True,
        remote_code="./model.py",
        punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',
        spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
        # vad_model="fsmn-vad",
        # vad_kwargs={"max_single_segment_time": 30000},
    )

    print("ASR模型初始化完成。")
except Exception as e:
    print(f"模型初始化失败: {e}")
    exit()

# --- 2. 配置音频和VAD参数 ---
MODEL_SAMPLE_RATE = 16000
FRAME_DURATION_MS = 30
CHUNK_SAMPLES = int(MODEL_SAMPLE_RATE * FRAME_DURATION_MS / 1000)
PADDING_DURATION_MS = 300
NUM_PADDING_FRAMES = int(PADDING_DURATION_MS / FRAME_DURATION_MS)

# --- 3. 生产者线程：专门负责音频采集 ---
def audio_capture_thread():
    """
    该线程的唯一职责是从麦克风读取音频数据，并将其放入队列。
    """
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
                # 出现IO错误时可以短暂休眠后重试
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


# --- 4. 消费者逻辑：在主线程中处理音频 ---
def main_processing_loop():
    """
    主处理循环，从队列中获取音频数据，执行VAD和ASR。
    """
    vad = webrtcvad.Vad(3)
    ring_buffer = collections.deque(maxlen=NUM_PADDING_FRAMES)
    triggered = False
    voiced_frames = []

    while not stop_event.is_set():
        try:
            # a. 从队列中获取音频帧，设置超时以避免永久阻塞
            frame_bytes = audio_queue.get(timeout=1.0)
            
            # b. 使用 webrtcvad 判断
            is_speech = vad.is_speech(frame_bytes, MODEL_SAMPLE_RATE)
            
            sys.stdout.write('1' if is_speech else '0')
            sys.stdout.flush()

            # c. VAD状态机逻辑
            if not triggered:
                ring_buffer.append((frame_bytes, is_speech))
                num_voiced = len([f for f, speech in ring_buffer if speech])
                if num_voiced > 0.9 * ring_buffer.maxlen:
                    triggered = True
                    sys.stdout.write('+(start)')
                    sys.stdout.flush()
                    for f, s in ring_buffer:
                        voiced_frames.append(f)
                    ring_buffer.clear()
            else:
                voiced_frames.append(frame_bytes)
                ring_buffer.append((frame_bytes, is_speech))
                num_unvoiced = len([f for f, speech in ring_buffer if not speech])
                if num_unvoiced > 0.9 * ring_buffer.maxlen:
                    sys.stdout.write('-(end)\n')
                    sys.stdout.flush()
                    triggered = False
                    
                    # d. 拼接并送入ASR模型 (耗时操作)
                    full_sentence_bytes = b''.join(voiced_frames)
                    
                    ring_buffer.clear()
                    voiced_frames = []
                    
                    print("\n一句话结束，开始识别...")
                    
                    waveform_int16 = np.frombuffer(full_sentence_bytes, dtype=np.int16)
                    waveform_float32 = waveform_int16.astype(np.float32) / 32768.0

                    try:
                        # asr_results = asr_model_offline(waveform_float32)
                        # print(f"+++++++++++++++++ {asr_results}")
                        # if asr_results and asr_results[0].get("text"):
                        #     print(f"识别结果: {rich_transcription_postprocess(asr_results[0]["text"])}\n")
                        # else:
                        #     print("识别失败或无结果。\n")
                        

                        res = asr_model_offline.generate(
                            input=waveform_float32,
                            cache={},
                            use_itn=True,
                            batch_size_s=60,
                        )
                        print(res)
                    except Exception as e:
                        print(f"ASR 推理失败: {e}\n")

        except queue.Empty:
            # 如果队列在1秒内都是空的，说明没有说话，继续循环
            # 这也使得我们可以检查 stop_event
            continue
        except Exception as e:
            print(f"主处理循环发生错误: {e}")
            break

# --- 5. 程序入口和线程管理 ---
if __name__ == '__main__':
    # 创建并启动生产者线程
    capture_thread = threading.Thread(target=audio_capture_thread)
    capture_thread.daemon = True # 设置为守护线程，主线程退出时它也会退出
    capture_thread.start()

    try:
        # 在主线程中运行消费者逻辑
        main_processing_loop()
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在停止程序...")
    finally:
        # 发送停止信号
        stop_event.set()
        
        # 等待音频采集线程结束
        # 由于是守护线程，join()不是必须的，但这是一个好的实践
        # capture_thread.join() 
        
        print("程序已完全停止。")