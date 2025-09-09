from funasr_onnx import Fsmn_vad

model = Fsmn_vad(quantize=True)

wav_path = "./output_audio_4_min.wav"

result = model(wav_path)
print(result)
