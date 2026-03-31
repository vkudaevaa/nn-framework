import numpy as np


def accuracy(y_pred, y_true):
    if y_pred.ndim > 1 and y_pred.shape[1] > 1:
        y_pred = np.argmax(y_pred, axis=1)
    y_true_flat = y_true.flatten().astype(int)
    return np.mean(y_pred.flatten() == y_true_flat)
