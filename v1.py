import pyaudio
import numpy as np
import collections
import sys
import webrtcvad # 导入 webrtcvad

from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from funasr.utils.postprocess_utils import rich_transcription_postprocess

# --- 1. 初始化模型 ---
print("正在初始化ASR模型...")

try:
    # 保持代码1中的ASR模型不变
    asr_pipeline = pipeline(
        task=Tasks.auto_speech_recognition,
        model='iic/SenseVoiceSmall', model_revision="master",
        punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', punc_model_revision="v2.0.3",
        spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
        spk_model_revision="v2.0.2"
    )

    # asr_pipeline = pipeline(
    #     task=Tasks.auto_speech_recognition,
    #     model='iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch', model_revision="v2.0.4",
    #     vad_model='iic/speech_fsmn_vad_zh-cn-16k-common-pytorch', vad_model_revision="v2.0.4",
    #     punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', punc_model_revision="v2.0.3",
    #     spk_model="iic/speech_campplus_sv_zh-cn_16k-common",spk_model_revision="v2.0.2",
    #     disable_update=True
    # )
    print("ASR模型初始化完成。")
except Exception as e:
    print(f"模型初始化失败: {e}")
    exit()

# --- 2. 配置音频和VAD参数 ---
MODEL_SAMPLE_RATE = 16000
# webrtcvad 要求帧时长必须是 10, 20, or 30 ms
FRAME_DURATION_MS = 10
CHUNK_SAMPLES = int(MODEL_SAMPLE_RATE * FRAME_DURATION_MS / 1000) # 480个采样点

# VAD 滑动窗口的填充时长，决定了VAD的灵敏度
# 较长的padding可以容忍句子中更长的静音
PADDING_DURATION_MS = 200
# 计算滑动窗口中的帧数
NUM_PADDING_FRAMES = int(PADDING_DURATION_MS / FRAME_DURATION_MS)

# --- 3. 初始化音频采集和VAD ---
mic = pyaudio.PyAudio()
stream = mic.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=MODEL_SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK_SAMPLES)

# 初始化 webrtcvad
# aggressiveness mode (0-3), 3 is the most aggressive
vad = webrtcvad.Vad(2) 

print("\n" + "="*50)
print("麦克风已启动，请开始说话...")
print(f"使用 webrtcvad 进行端点检测。")
print("按 Ctrl+C 停止程序。")
print("="*50 + "\n")

# --- 4. 初始化 vad_collector 逻辑所需的状态变量 ---
# 使用 deque 作为环形缓冲区/滑动窗口
ring_buffer = collections.deque(maxlen=NUM_PADDING_FRAMES)
# 状态机: False=未触发（静音），True=已触发（正在说话）
triggered = False
# 用于缓存一整句话的音频帧
voiced_frames = []


try:
    while True:
        # a. 读取一个固定大小的音频帧
        frame_bytes = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)
        
        if len(frame_bytes) < CHUNK_SAMPLES * 2:
            print("音频流读取异常，跳过...")
            continue
            
        # b. 使用 webrtcvad 判断当前帧是否包含语音
        is_speech = vad.is_speech(frame_bytes, MODEL_SAMPLE_RATE)
        
        # 实时打印VAD检测状态，'1'代表语音，'0'代表静音
        sys.stdout.write('1' if is_speech else '0')
        sys.stdout.flush()

        # c. 根据 VAD 结果更新状态机 (vad_collector 核心逻辑)
        if not triggered:
            # --- 未触发状态 ---
            ring_buffer.append((frame_bytes, is_speech))
            # 计算缓冲区中语音帧的数量
            num_voiced = len([f for f, speech in ring_buffer if speech])
            
            # 如果缓冲区中大部分是语音帧，则触发状态
            if num_voiced > 0.9 * ring_buffer.maxlen:
                triggered = True
                sys.stdout.write('+(start)')
                sys.stdout.flush()
                # 将缓冲区内所有帧（包括开始说话前的静音部分）加入到句子缓存
                for f, s in ring_buffer:
                    voiced_frames.append(f)
                ring_buffer.clear()
        else:
            # --- 已触发状态 ---
            voiced_frames.append(frame_bytes)
            ring_buffer.append((frame_bytes, is_speech))
            # 计算缓冲区中非语音帧的数量
            num_unvoiced = len([f for f, speech in ring_buffer if not speech])
            
            # 如果缓冲区中大部分是静音帧，则认为一句话结束，取消触发
            if num_unvoiced > 0.9 * ring_buffer.maxlen:
                sys.stdout.write('-(end)\n')
                sys.stdout.flush()
                triggered = False
                
                # d. 拼接整个句子的音频并送入ASR模型
                # 使用 b''.join() 高效拼接字节串
                full_sentence_bytes = b''.join(voiced_frames)
                
                # 清空，为下一句话做准备
                ring_buffer.clear()
                voiced_frames = []

                print("\n一句话结束，开始识别...")
                
                # 将字节数据转换为ASR模型所需的 float32 numpy 数组
                waveform_int16 = np.frombuffer(full_sentence_bytes, dtype=np.int16)
                waveform_float32 = waveform_int16.astype(np.float32) / 32768.0

                # 调用离线ASR模型
                try:
                    asr_results = asr_pipeline(waveform_float32)
                    if asr_results and asr_results[0].get("text"):
                        print(f"识别结果: {rich_transcription_postprocess(asr_results[0]["text"])}\n")
                    else:
                        print("识别失败或无结果。\n")
                    
                except Exception as e:
                    print(f"ASR 推理失败: {e}\n")


except KeyboardInterrupt:
    print("\n程序被用户停止。")
finally:
    # 清理资源
    if 'stream' in locals() and stream.is_active():
        stream.stop_stream()
        stream.close()
    if 'mic' in locals():
        mic.terminate()
    print("音频流已关闭。")