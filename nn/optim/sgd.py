class SGD:
    def __init__(self, parameters, lr=0.01):
        self.parameters = parameters
        self.lr = lr

    def zero_grad(self):
        pass

    def step(self, weight_decay=0.0):
        for p, g in self.parameters:
            if weight_decay != 0.0:
                p -= self.lr * weight_decay * p
            p -= self.lr * g
