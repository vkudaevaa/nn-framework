import numpy as np


class CrossEntropy:
    def __call__(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
        if y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1):
            y_true_indices = y_true.flatten().astype(int)
            self.y_true_onehot = np.zeros_like(y_pred)
            self.y_true_onehot[np.arange(len(y_pred)), y_true_indices] = 1
        else:
            self.y_true_onehot = y_true
        self.y_pred = y_pred
        loss = -np.mean(np.sum(self.y_true_onehot * np.log(y_pred), axis=1))
        return loss

    def backward(self, y_pred, y_true):
        y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
        if y_true.ndim == 1 or (y_true.ndim == 2 and y_true.shape[1] == 1):
            y_true = y_true.flatten().astype(int)
            y_onehot = np.zeros_like(y_pred)
            y_onehot[np.arange(len(y_pred)), y_true] = 1
        else:
            y_onehot = y_true
        return (y_pred - y_onehot) / y_pred.shape[0]

    def accuracy(self, y_pred, y_true):
        y_pred_labels = np.argmax(y_pred, axis=1)
        if y_true.ndim == 2 and y_true.shape[1] > 1:
            y_true_labels = np.argmax(y_true, axis=1)
        else:
            y_true_labels = y_true.flatten().astype(int)
        return np.mean(y_pred_labels == y_true_labels)
