import pyaudio
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
import sys

# 音频参数，必须与模型要求一致
SAMPLE_RATE = 16000  # 8k 模型，所以采样率是 8000
FORMAT = pyaudio.paInt16
CHANNELS = 1
CHUNK_SIZE = 512  # 每次从麦克风读取的音频帧数

# --- 2. 加载模型 ---
# 第一次运行此脚本时，会自动从 ModelScope 下载模型，可能需要一些时间。
print("正在加载语音识别模型，首次加载会下载模型文件，请稍候...")
try:
    anference_pipeline = pipeline(
        task=Tasks.auto_speech_recognition,
        model="damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx",
    )
    print("模型加载完成！")
except Exception as e:
    print(f"模型加载失败: {e}")
    sys.exit(1)


# --- 3. 初始化麦克风输入 ---
p = pyaudio.PyAudio()

try:
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK_SIZE)
except IOError as e:
    print(f"无法打开麦克风。请检查您的麦克风是否已连接并授权。错误: {e}")
    p.terminate()
    sys.exit(1)

print("\n" + "="*50)
print("麦克风已开启，请开始说话... (按 Ctrl+C 退出)")
print("="*50 + "\n")

# 用于存储当前句子的部分结果
current_sentence = ""

# --- 4. 实时识别循环 ---
try:
    while True:
        # 从麦克风读取音频数据
        audio_chunk = stream.read(CHUNK_SIZE, exception_on_overflow=False)

        rec_result = anference_pipeline(
            audio_in=audio_chunk,
            param_dict={"decoding_model": "normal"},
        )

        print(f"+++++++++++++++++++++ {rec_result}\n")
        if rec_result and 'text' in rec_result:
            text = rec_result['text']
            # is_final 标志表示一句话是否结束
            is_final = rec_result.get('is_final', False)

            if not is_final:
                # 阶段一：实时更新的中间结果
                # 使用 \r 实现单行刷新，提供流畅的实时字幕效果
                current_sentence += text
                print("实时识别中: " + current_sentence + '\r')
            else:
                # 阶段二：一句话结束，输出最终结果
                final_text = current_sentence + text
                # # 清空当前行并打印最终结果
                # sys.stdout.write(' ' * (len(current_sentence + text) + 20) + '\r')
                # sys.stdout.flush()
                print(f"最终结果: {final_text}")
                
                # 如果一句话结束，重置 current_sentence
                # 注意：这个模型的逻辑是，`is_final=True` 时返回的是整句话
                # 所以我们直接打印 text 即可，并重置缓存
                # 但为了更稳健地处理各种情况，拼接是一种好习惯
                current_sentence = "" 

except KeyboardInterrupt:
    # 用户按下 Ctrl+C，优雅地退出
    print("\n程序已停止。")

except Exception as e:
    print(f"\n发生错误: {e}")

finally:
    # --- 5. 清理资源 ---
    print("正在关闭麦克风和资源...")
    stream.stop_stream()
    stream.close()
    p.terminate()
    print("清理完毕。")


# from modelscope.pipelines import pipeline
# from modelscope.utils.constant import Tasks

# inference_pipeline = pipeline(
#     task=Tasks.auto_speech_recognition,
#     model='damo/speech_UniASR_asr_2pass-cn-dialect-16k-vocab8358-tensorflow1-offline')

# rec_result = inference_pipeline(audio_in='https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav')
# print(rec_result)