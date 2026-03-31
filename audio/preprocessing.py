import os
import numpy as np
from .loader import load_audio, list_audio_files
from .features import mfcc


def build_dataset_from_folders(root_folder, n_mfcc=20, sr=22050, max_files_per_class=None):
    X, y, labels = [], [], []
    class_names = sorted([d for d in os.listdir(root_folder) if os.path.isdir(os.path.join(root_folder, d))])
    for idx, class_name in enumerate(class_names):
        folder = os.path.join(root_folder, class_name)
        audio_files = list_audio_files(folder)
        if max_files_per_class:
            audio_files = audio_files[:max_files_per_class]
        for path in audio_files:
            signal, _ = load_audio(path, sample_rate=sr)
            feats = mfcc(signal, sr=sr, n_mfcc=n_mfcc)
            X.append(np.mean(feats, axis=0))
            y.append(idx)
        labels.append(class_name)
    return np.array(X), np.array(y), class_names
