import pyaudio
import numpy as np
import time
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks

cache = {}
# --- 1. 初始化模型 ---
print("正在初始化模型...")
try:
    # VAD 模型在 CPU 上运行足够快
    vad_model = AutoModel(model="fsmn-vad",disable_pbar=True, device="cpu",vad_kwargs={"max_single_segment_time": 30000})
    
    # 使用非流式模型进行识别，准确率更高
    # asr_model_offline = AutoModel(model="paraformer-zh") # funasr会自动选择CPU或GPU


    asr_model_offline = AutoModel(
        model="iic/SenseVoiceSmall",
        trust_remote_code=True,
        remote_code="./model.py",
        # vad_model="fsmn-vad",
        # vad_kwargs={"max_single_segment_time": 30000},
    )

    # asr_model_offline = pipeline(
    #     task=Tasks.auto_speech_recognition,
    #     model='iic/SenseVoiceSmall',
    #     model_revision="master",
    #     punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch', punc_model_revision="v2.0.3",
    #     spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
    #     spk_model_revision="v2.0.2"
    #     # device="cuda:0",
    # )

    print("模型初始化完成。")
except Exception as e:
    print(f"模型初始化失败: {e}")
    exit()

# --- 2. 配置音频和处理参数 ---
MODEL_SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 300  # 每次处理的块时长（毫秒）
CHUNK_SAMPLES = int(MODEL_SAMPLE_RATE * CHUNK_DURATION_MS / 1000) # 3200个采样点
CHUNK_BYTES = CHUNK_SAMPLES * 2 # 每个采样点2字节 (int16)

# VAD 判断句子结束的静音阈值
# 3 * 200ms = 600ms 的连续静音
SILENCE_THRESHOLD_CHUNKS = 1

# --- 3. 初始化音频采集 ---
mic = pyaudio.PyAudio()
stream = mic.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=MODEL_SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK_SAMPLES)

print("\n" + "="*50)
print("麦克风已启动，请开始说话...")
print(f"当您说完一句话并停顿约 {SILENCE_THRESHOLD_CHUNKS * 200} 毫秒后，将开始识别。")
print("按 Ctrl+C 停止程序。")
print("="*50 + "\n")

# --- 4. 初始化状态变量 ---
is_speaking = False         # 当前是否在说话
sentence_buffer = []      # 用于缓存一整句话的音频块
silence_counter = 0         # 连续静音块的计数器

try:
    while True:
        # a. 读取一个固定大小的音频块
        data_bytes = stream.read(CHUNK_SAMPLES, exception_on_overflow=False)

        # b. 将二进制数据转换为模型期望的格式 (float32, 归一化)
        waveform_int16 = np.frombuffer(data_bytes, dtype=np.int16)
        waveform_float32 = waveform_int16.astype(np.float32) / 32768.0

        # c. VAD 判断当前块是否包含语音
        #    需要增加 batch 维度 -> (1, n_samples)
        try:
            vad_results = vad_model.generate(waveform_float32)
            # 检查VAD输出，看是否有语音片段
            # print(f"++++++++++++++++ {vad_results}")
            is_speech_chunk = vad_results and vad_results[0].get("value") and len(vad_results[0]["value"]) > 0
        except Exception as e:
            print(f"VAD 推理失败: {e}")
            is_speech_chunk = False # 出错时默认为静音

        # d. 根据 VAD 结果更新状态机
        if is_speech_chunk:
            # 如果检测到语音
            if not is_speaking:
                # 从静音 -> 说话，一句话的开始
                print("检测到语音开始...")
                is_speaking = True
                sentence_buffer.clear() # 清空上一句的缓存

            # 将当前语音块加入句子缓冲区
            sentence_buffer.append(waveform_float32)
            silence_counter = 0 # 重置静音计数器
        
        else:
            # 如果是静音块
            if is_speaking:
                # 从说话 -> 静音
                silence_counter += 1
                print(f"检测到静音... ({silence_counter}/{SILENCE_THRESHOLD_CHUNKS})")

                if silence_counter >= SILENCE_THRESHOLD_CHUNKS:
                    # 连续静音达到阈值，认为一句话结束
                    print("\n一句话结束，开始识别...")
                    is_speaking = False

                    # e. 拼接整个句子的音频并送入ASR模型
                    if sentence_buffer:
                        full_sentence_waveform = np.concatenate(sentence_buffer)

                        # 调用离线ASR模型
                        # asr_results = asr_model_offline(full_sentence_waveform)
                        # print(f"+++++++++++++++++++ {asr_results}\n")
                        # if asr_results and asr_results[0].get("text"):
                        #     print(f"识别结果: +++++++++++++++ {rich_transcription_postprocess(asr_results[0]["text"])}\n")
                        # else:
                        #     print("识别失败或无结果。\n")


                        asr_results = asr_model_offline.generate(
                            input=full_sentence_waveform,
                            cache=cache,
                            language="auto",  # "zh", "en", "yue", "ja", "ko", "nospeech"
                            use_itn=True,
                            # batch_size_s=60,
                            merge_vad=True,
                            merge_length_s=15,
                        )

                        print(f"++++++++++++++++++++++++ {rich_transcription_postprocess(asr_results[0]["text"])}")

                    sentence_buffer.clear() # 清空缓冲区
                    silence_counter = 0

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