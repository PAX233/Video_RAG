import moviepy
import os

from numpy import rec
import config
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from pydub import AudioSegment

inference_pipeline = pipeline(task = Tasks.auto_speech_recognition, model = config.AUDIO_MODEL)

audio_path = './tmp/audio.wav'

def extract_audio(video_path, audio_path):
    video = moviepy.VideoFileClip(video_path)

    try:
        audio = video.audio
        audio.write_audiofile(audio_path)
    finally:
        video.close()

def audio_to_text(input_file: str, segment_length: int = 15, overlap: int = 0):

    audio = AudioSegment.from_wav(input_file)

    # base_name = os.path.splitext(os.path.basename(input_file))[0]

    segment_lenth_ms = segment_length * 1000
    overlap_ms = overlap * 1000
    step_ms = segment_lenth_ms - overlap_ms

    total_ms = len(audio)
    res = ""

    # segment_count = 0
    for start_ms in range(0, total_ms, step_ms):
        end_ms = start_ms + segment_lenth_ms
        end_ms = min(end_ms, total_ms)

        segment = audio[start_ms:end_ms]
        segment.export("./tmp/tmp_segment.wav",format = 'wav')

        rec_result = inference_pipeline(input = './tmp/tmp_segment.wav', language=None)
        res+=rec_result[0]["text"]
        # segment_count += 1
    return res

def extract_audio_text(video_path, audio_path = audio_path):
    extract_audio(video_path, audio_path)
    res = audio_to_text(audio_path)
    return res

if __name__ == '__main__':
    video_path = 'data/学历.mp4'
    audio_path = 'data/学历.wav'
    extract_audio(video_path, audio_path)
    print('音频提取完成')

    res = audio_to_text(audio_path)
    print(res)
    print('音频转文字完成')

    res = extract_audio_text(video_path, audio_path)
    print(res)
    print('音频转文字完成')

