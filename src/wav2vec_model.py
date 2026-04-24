import torch
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# Load model once (important)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-base-960h")

def get_emissions(signal, sr):
    # Resample to 16kHz (REQUIRED)
    if sr != 16000:
        import librosa
        signal = librosa.resample(signal, orig_sr=sr, target_sr=16000)
        sr = 16000

    input_values = processor(signal, return_tensors="pt", sampling_rate=sr).input_values

    with torch.no_grad():
        logits = model(input_values).logits

    # Convert to probabilities
    emissions = torch.log_softmax(logits, dim=-1)

    return emissions

def text_to_ids(text):
    text = text.upper()
    text = text.replace(" ", "|")
    tokens = processor.tokenizer(text).input_ids
    return tokens

# add at bottom
def get_tokenizer():
    return processor.tokenizer