from pydub import AudioSegment

# 读取 MP3 文件
audio = AudioSegment.from_mp3("output_audio_4_min.mp3")

# 转换为 16kHz 单声道 WAV
audio = audio.set_frame_rate(16000).set_channels(1)

# 导出为 WAV 文件
audio.export("output_audio_4_min.wav", format="wav")
