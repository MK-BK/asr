from funasr import AutoModel
import numpy as np
import soundfile

chunk_size = [5, 50, 5]  # [0, 10, 5] 600ms, [0, 8, 4] 480ms
encoder_chunk_look_back = 4  # number of chunks to lookback for encoder self-attention
decoder_chunk_look_back = 1  # number of encoder chunks to lookback for decoder cross-attention
model = AutoModel(
    model="iic/speech_paraformer_asr_nat-zh-cn-16k-common-vocab8404-online",
    # vad_model='iic/speech_fsmn_vad_zh-cn-16k-common-pytorch',
    punc_model='iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch',
    spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
    disable_update=True
)

speech, sample_rate = soundfile.read("../resources/output_audio_1_min.wav")
speech = np.mean(speech, axis=1)  
speech = speech.astype(np.float32)

chunk_stride = chunk_size[1] * 960  # 600ms、480ms

cache = {}
total_chunk_num = int(len((speech) - 1) / chunk_stride + 1)
for i in range(total_chunk_num):
    speech_chunk = speech[i * chunk_stride : (i + 1) * chunk_stride]
    is_final = i == total_chunk_num - 1
    res = model.generate(
        input=speech_chunk,
        cache=cache,
        is_final=is_final,
        chunk_size=chunk_size,
        encoder_chunk_look_back=encoder_chunk_look_back,
        decoder_chunk_look_back=decoder_chunk_look_back,
    )
    print(res)