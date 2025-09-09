# import io
# import numpy as np
# import torch
# torch.set_num_threads(1)

# import torchaudio
# import matplotlib
# import matplotlib.pylab as plt
# import pyaudio

# FORMAT = pyaudio.paInt16
# CHANNELS = 1
# SAMPLE_RATE = 16000
# CHUNK = int(SAMPLE_RATE / 10)



# # Taken from utils_vad.py
# def validate(model,
#              inputs: torch.Tensor):
#     with torch.no_grad():
#         outs = model(inputs)
#     return outs

# # Provided by Alexander Veysov
# def int2float(sound):
#     abs_max = np.abs(sound).max()
#     sound = sound.astype('float32')
#     if abs_max > 0:
#         sound *= 1/32768
#     sound = sound.squeeze()  # depends on the use case
#     return sound


# model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
#                               model='silero_vad',
#                               force_reload=False)

# (get_speech_timestamps,
#  save_audio,
#  read_audio,
#  VADIterator,
#  collect_chunks) = utils

# audio = pyaudio.PyAudio()

# num_samples = 512

# stream = audio.open(format=FORMAT,
#                     channels=CHANNELS,
#                     rate=SAMPLE_RATE,
#                     input=True,
#                     frames_per_buffer=CHUNK)
# data = []
# voiced_confidences = []

# frames_to_record = 50

# print("Started Recording")

# for i in range(0, frames_to_record):
#     audio_chunk = stream.read(num_samples)
    
#     # in case you want to save the audio later
#     data.append(audio_chunk)
    
#     audio_int16 = np.frombuffer(audio_chunk, np.int16);

#     audio_float32 = int2float(audio_int16)
    
#     # get the confidences and add them to the list to plot them later
#     new_confidence = model(torch.from_numpy(audio_float32), 16000).item()
#     voiced_confidences.append(new_confidence)
    
# print("Stopped the recording")

# # plot the confidences for the speech
# plt.figure(figsize=(20,6))
# plt.plot(voiced_confidences)
# plt.show()



import torch
import sounddevice as sd
import numpy as np

# --- 1. 加载 Silero VAD 模型 ---
# 和之前一样，从 torch.hub 加载模型和工具
try:
    model, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                  model='silero_vad',
                                  force_reload=False,  # 第一次运行后可以设为 False
                                  onnx=False) # 如果需要ONNX，可以设为True
except Exception as e:
    print(f"加载模型失败: {e}")
    print("请检查你的网络连接。如果问题持续，请尝试设置 force_reload=True")
    exit()

(get_speech_timestamps,
 save_audio,
 read_audio,
 VADIterator,
 collect_chunks) = utils

# --- 2. 设置音频流参数 ---
SAMPLING_RATE = 16000  # VAD 模型要求的采样率
CHANNELS = 1           # 单声道
BLOCK_SIZE = 512      # 每次从流中读取的帧数（可以调整）
DTYPE = 'int16'        # 麦克风输入的常用数据类型

# --- 3. 核心 VAD 处理逻辑 ---
# 我们需要一个状态变量来避免重复打印
is_speaking = False
# VAD 的置信度阈值，可以根据环境噪音进行调整
THRESHOLD = 0.4 

# 定义一个回调函数，sounddevice 会在每次收集到新的音频数据时调用它
def audio_callback(indata, frames, time, status):
    global is_speaking

    if status:
        print(status)
        
    # 将 NumPy 数组转换为 PyTorch 张量
    # 注意：Silero VAD 模型期望的是 float32 类型的张量
    # 我们需要将 int16 的数据 (-32768 到 32767) 归一化到 -1.0 到 1.0
    audio_float32 = indata.flatten().astype(np.float32) / 32768.0
    audio_tensor = torch.from_numpy(audio_float32)

    # 将张量传递给 VAD 模型
    speech_prob = model(audio_tensor, SAMPLING_RATE).item()

    # 获取当前的语音状态
    current_speech = speech_prob > THRESHOLD

    # 状态发生变化时打印信息
    if current_speech and not is_speaking:
        print(f"检测到语音开始 (置信度: {speech_prob:.2f})")
        is_speaking = True
    elif not current_speech and is_speaking:
        print("语音结束")
        is_speaking = False
        
# --- 4. 启动音频流 ---
try:
    print("正在启动麦克风监听...")
    print("请说话... (按 Ctrl+C 停止)")

    with sd.InputStream(samplerate=SAMPLING_RATE, 
                       blocksize=BLOCK_SIZE, 
                       channels=CHANNELS, 
                       dtype=DTYPE,
                       callback=audio_callback):
        # 让程序保持运行，直到用户中断
        while True:
            # 可以在这里执行其他任务，或者直接 sleep
            sd.sleep(1000)

except KeyboardInterrupt:
    print("\n程序已停止。")
except Exception as e:
    print(f"发生错误: {e}")