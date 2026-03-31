import numpy as np
from ..module import Module


class Linear(Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        limit = np.sqrt(6 / (in_features + out_features))
        self.W = np.random.uniform(-limit, limit, (in_features, out_features)).astype(np.float64)
        self.b = np.zeros(out_features, dtype=np.float64) if bias else None
        self.grad_W = np.zeros_like(self.W)
        self.grad_b = np.zeros_like(self.b) if bias else None

    def forward(self, x):
        self.x = x
        out = x @ self.W
        if self.b is not None:
            out = out + self.b
        return out

    def backward(self, grad):
        self.grad_W[:] = self.x.T @ grad
        if self.b is not None:
            self.grad_b[:] = np.sum(grad, axis=0)
        dx = grad @ self.W.T
        return dx

    def parameters(self):
        params = []
        params.append((self.W, self.grad_W))
        if self.b is not None:
            params.append((self.b, self.grad_b))
        return params
