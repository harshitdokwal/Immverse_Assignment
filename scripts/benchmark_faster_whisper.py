import time
from jiwer import wer
from faster_whisper import WhisperModel
from utils import get_memory_usage

def run_faster_whisper(df, audio_dir):
    model = WhisperModel('base', device='cpu', compute_type='int8')
    refs, preds = [], []
    start_mem = get_memory_usage()
    start_time = time.time()
    for _, row in df.iterrows():
        segments, _ = model.transcribe(f"{audio_dir}/{row['path']}")
        text = ' '.join(seg.text for seg in segments)
        refs.append(row['sentence'].lower())
        preds.append(text.lower())
    end_time = time.time()
    end_mem = get_memory_usage()
    return {
        'wer': wer(refs, preds),
        'avg_time': (end_time - start_time) / len(refs),
        'memory': end_mem - start_mem
    }
