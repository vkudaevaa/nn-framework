import numpy as np


class Adam:
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.m = [0 * p for p, _ in parameters]
        self.v = [0 * p for p, _ in parameters]
        self.t = 0

    def zero_grad(self):
        pass

    def step(self, weight_decay=0.0):
        self.t += 1
        for i, (p, g) in enumerate(self.parameters):
            if weight_decay != 0.0:
                g = g + weight_decay * p
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
