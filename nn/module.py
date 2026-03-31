import numpy as np


class Module:

    def __init__(self):
        self.training = True

    def forward(self, x):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError

    def parameters(self):
        return []

    def zero_grad(self):
        for p, g in self.parameters():
            g[...] = 0

    def train(self):
        self.training = True
        return self

    def eval(self):
        self.training = False
        return self
