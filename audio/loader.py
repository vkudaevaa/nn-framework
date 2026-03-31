import os
import numpy as np


def list_audio_files(folder, extensions=None):
    if extensions is None:
        extensions = ['.wav', '.mp3', '.flac', '.ogg']
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in extensions:
                out.append(os.path.join(root, f))
    return out


def load_audio(path, sample_rate=22050):
    try:
        import librosa
    except ImportError as e:
        raise ImportError('Install librosa for audio loading: pip install librosa') from e
    sig, sr = librosa.load(path, sr=sample_rate, mono=True)
    return sig, sr
