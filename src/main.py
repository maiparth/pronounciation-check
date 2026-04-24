import matplotlib.pyplot as plt
import numpy as np
import librosa.display
from audio_utils import load_audio
from features import compute_spectrogram
from wav2vec_model import text_to_ids
from viterbi import viterbi_align
from gop import compute_gop
from wav2vec_model import get_tokenizer
from pathlib import Path

file_path = "/home/parth/dataset/SVBI/wav/arctic_a0001.wav"

signal, sr = load_audio(file_path)
signal = signal[:5 * sr]
spec = compute_spectrogram(signal, sr)

plt.figure(figsize=(10, 4))
librosa.display.specshow(librosa.amplitude_to_db(spec, ref=np.max),
                         sr=sr,
                         x_axis='time',
                         y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title("Spectrogram")
plt.tight_layout()
plt.savefig('my_plot.png')
print("Plot saved as my_plot.png")

from wav2vec_model import get_emissions

emissions = get_emissions(signal, sr)

print("Emission shape:", emissions.shape)

text = Path("/home/parth/dataset/SVBI/transcript/arctic_a0001.txt").read_text()
text = text.upper()
text = text.replace(" ", "|")
tokens= text_to_ids(text)

path = viterbi_align(emissions, tokens)

print("Alignment path length:", len(path))




gop_scores = compute_gop(emissions, path, tokens)

print("GOP Scores:", gop_scores)

def detect_errors(gop_scores, threshold=-5):
    errors = []
    for i, score in enumerate(gop_scores):
        if score < threshold:
            errors.append(i)
    return errors

errors = detect_errors(gop_scores)

print("Mispronounced token indices:", errors)

tokenizer = get_tokenizer()
decoded_tokens = tokenizer.convert_ids_to_tokens(tokens)

print("TOKENS: ",decoded_tokens)

print("\nDetailed Results:\n")

for i, (token, score) in enumerate(zip(decoded_tokens, gop_scores)):
    if token == '|':
        print(" ", end="")
        continue
    
    if i in errors:
        print(f"[{token}]", end="")  # highlight error
    else:
        print(token, end="")

print("\n\nToken-wise scores:\n")

for token, score in zip(decoded_tokens, gop_scores):
    if token == '|':
        print("SPACE:", round(score, 2))
    else:
        print(f"{token}: {round(score, 2)}")