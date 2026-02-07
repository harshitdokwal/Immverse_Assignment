import pandas as pd
from load_data import load_dataset
from benchmark_faster_whisper import run_faster_whisper
from benchmark_whisper import run_whisper
from benchmark_wav2vec2 import run_wav2vec2

CSV_PATH = 'data/commonvoice/commonvoice-v24_en-AU.csv'
AUDIO_DIR = 'data/commonvoice/audio_files'

df = load_dataset(CSV_PATH, AUDIO_DIR)

results = {
    'Faster-Whisper': run_faster_whisper(df, AUDIO_DIR),
    'Whisper': run_whisper(df, AUDIO_DIR),
    'Wav2Vec2': run_wav2vec2(df, AUDIO_DIR)
}

results_df = pd.DataFrame.from_dict(results, orient='index')
results_df.to_csv('results/asr_benchmark_results.csv')
print(results_df)
