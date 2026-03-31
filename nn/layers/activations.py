import numpy as np
from ..module import Module


class ReLU(Module):
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad):
        return grad * self.mask


class Sigmoid(Module):
    def forward(self, x):
        self.out = 1 / (1 + np.exp(-x))
        return self.out

    def backward(self, grad):
        return grad * self.out * (1 - self.out)


class Softmax(Module):
    def forward(self, x):
        x = x - np.max(x, axis=1, keepdims=True)
        exp_x = np.exp(x)
        self.out = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return self.out

    def backward(self, grad):
        dx = np.empty_like(grad)
        for i, (y, g) in enumerate(zip(self.out, grad)):
            y = y.reshape(-1, 1)
            jac = np.diagflat(y) - y @ y.T
            dx[i] = jac @ g
        return dx


class Dropout(Module):
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if self.training:
            self.mask = (np.random.rand(*x.shape) >= self.p).astype(np.float64)
            return x * self.mask / (1.0 - self.p)
        return x

    def backward(self, grad):
        return grad * self.mask / (1.0 - self.p) if self.training else grad
