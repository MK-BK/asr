import soundfile
from funasr import AutoModel
import numpy as np

from funasr.utils.postprocess_utils import rich_transcription_postprocess


model_dir = "iic/SenseVoiceSmall"

model = AutoModel(
    model=model_dir,
    trust_remote_code=True,
    remote_code="./model.py",
    vad_model="fsmn-vad",
    vad_kwargs={"max_single_segment_time": 30000},
)


speech, sample_rate = soundfile.read("output_audio_4_min.wav")
speech = np.mean(speech, axis=1)  
speech = speech.astype(np.float32)

chunk_size = [5, 50, 5]  # [0, 10, 5] 600ms, [0, 8, 4] 480ms
chunk_stride = chunk_size[1] * 960  # 600ms、480ms

cache = {}

total_chunk_num = int(len((speech) - 1) / chunk_stride + 1)

for i in range(total_chunk_num):
    speech_chunk = speech[i * chunk_stride : (i + 1) * chunk_stride]
    res = model.generate(
        input=speech_chunk,
        cache={},
        language="auto",  # "zh", "en", "yue", "ja", "ko", "nospeech"
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
        merge_length_s=15,
    )

    # res = model.generate(
    #     input=speech_chunk,
    #     cache={},
    #     language="auto", # "zh", "en", "yue", "ja", "ko", "nospeech"
    #     use_itn=True,
    #     batch_size=64, 
    # )
    text = rich_transcription_postprocess(res[0]["text"])
    print(f"++++++++++++++++++++++++ {res}")
