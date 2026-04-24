import numpy as np
import librosa

def compute_spectrogram(signal, sr):
    stft = librosa.stft(signal, n_fft=512, hop_length=256)
    spectrogram = np.abs(stft)
    return spectrogram