import numpy as np


class Dataset:
    def __init__(self, x, y):
        self.x = np.array(x, dtype=np.float64)
        self.y = np.array(y)
        assert len(self.x) == len(self.y)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

    def map(self, func):
        x_new, y_new = zip(*[func(xi, yi) for xi, yi in zip(self.x, self.y)])
        return Dataset(np.stack(x_new), np.stack(y_new))

    def shuffle(self, seed=None):
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(self.x))
        return Dataset(self.x[idx], self.y[idx])

    def split(self, ratio=0.8, seed=None):
        n = len(self.x)
        idx = np.arange(n)
        if seed is not None:
            np.random.seed(seed)
        np.random.shuffle(idx)
        split = int(n * ratio)
        return Dataset(self.x[idx[:split]], self.y[idx[:split]]), Dataset(self.x[idx[split:]], self.y[idx[split:]])
