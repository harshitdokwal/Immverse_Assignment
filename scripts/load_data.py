import os, pandas as pd

def load_dataset(csv_path, audio_dir, sample_size=150):
    df = pd.read_csv(csv_path)
    df = df[['path','sentence']].dropna()
    files = set(os.listdir(audio_dir))
    df = df[df['path'].isin(files)]
    return df.sample(sample_size, random_state=42)
