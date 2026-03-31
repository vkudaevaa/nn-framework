import numpy as np


def mfcc(signal, sr=22050, n_mfcc=13, n_fft=2048, hop_length=512):
    try:
        import librosa
    except ImportError as e:
        raise ImportError('Install librosa for MFCC extraction: pip install librosa') from e
    return librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=n_mfcc, n_fft=n_fft, hop_length=hop_length).T


def spectral_flatness(signal):
    eps = 1e-8
    spectrum = np.abs(np.fft.rfft(signal)) + eps
    geometric = np.exp(np.mean(np.log(spectrum)))
    arithmetic = np.mean(spectrum)
    return geometric / arithmetic
