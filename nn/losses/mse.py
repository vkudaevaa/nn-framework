import numpy as np


class MSE:
    def __call__(self, y_pred, y_true):
        y_pred = y_pred.astype(np.float64)
        y_true = y_true.astype(np.float64)
        self.diff = y_pred - y_true
        return np.mean(np.sum(self.diff**2, axis=1))

    def backward(self, y_pred, y_true):
        n = y_true.shape[0]
        return 2 * (y_pred - y_true) / n

    def accuracy(self, y_pred, y_true):
        if y_true.ndim == 2 and y_true.shape[1] > 1:
            y_pred_class = np.argmax(y_pred, axis=1)
            y_true_class = np.argmax(y_true, axis=1)
            return np.mean(y_pred_class == y_true_class)
        return np.mean(np.isclose(y_pred.flatten(), y_true.flatten(), atol=1e-3))
