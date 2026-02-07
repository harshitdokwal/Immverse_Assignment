import time, whisper
from jiwer import wer
from utils import get_memory_usage

def run_whisper(df, audio_dir):
    model = whisper.load_model('base')
    refs, preds = [], []
    start_mem = get_memory_usage()
    start_time = time.time()
    for _, row in df.iterrows():
        result = model.transcribe(f"{audio_dir}/{row['path']}")
        refs.append(row['sentence'].lower())
        preds.append(result['text'].lower())
    end_time = time.time()
    end_mem = get_memory_usage()
    return {
        'wer': wer(refs, preds),
        'avg_time': (end_time - start_time) / len(refs),
        'memory': end_mem - start_mem
    }
