import librosa

def load_audio(file_path):
    signal, sr = librosa.load(file_path, sr=None)
    return signal, sr