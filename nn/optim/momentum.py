class MomentumSGD:
    def __init__(self, parameters, lr=0.01, momentum=0.9):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum
        self.v = [0 * p for p, _ in parameters]

    def zero_grad(self):
        pass

    def step(self, weight_decay=0.0):
        for i, (p, g) in enumerate(self.parameters):
            if weight_decay != 0.0:
                g = g + weight_decay * p
            self.v[i] = self.momentum * self.v[i] + self.lr * g
            p -= self.v[i]
