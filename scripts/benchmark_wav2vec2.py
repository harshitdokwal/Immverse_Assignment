import time, torch, torchaudio
from jiwer import wer
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from utils import get_memory_usage

def run_wav2vec2(df, audio_dir):
    processor = Wav2Vec2Processor.from_pretrained('facebook/wav2vec2-base-960h')
    model = Wav2Vec2ForCTC.from_pretrained('facebook/wav2vec2-base-960h')
    model.eval()
    refs, preds = [], []
    start_mem = get_memory_usage()
    start_time = time.time()
    for _, row in df.iterrows():
        speech, sr = torchaudio.load(f"{audio_dir}/{row['path']}")
        inputs = processor(speech.squeeze(), sampling_rate=sr, return_tensors='pt')
        with torch.no_grad():
            logits = model(inputs.input_values).logits
        pred_ids = torch.argmax(logits, dim=-1)
        text = processor.batch_decode(pred_ids)[0]
        refs.append(row['sentence'].lower())
        preds.append(text.lower())
    end_time = time.time()
    end_mem = get_memory_usage()
    return {
        'wer': wer(refs, preds),
        'avg_time': (end_time - start_time) / len(refs),
        'memory': end_mem - start_mem
    }
