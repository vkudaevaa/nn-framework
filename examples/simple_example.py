import numpy as np

from nn.data.dataset import Dataset
from nn.data.dataloader import DataLoader
from nn.model import Sequential
from nn.layers.linear import Linear
from nn.layers.activations import ReLU, Softmax
from nn.losses.cross_entropy import CrossEntropy
from nn.optim.sgd import SGD


def run():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([0, 1, 1, 0])
    Y = np.eye(2)[y]

    ds = Dataset(X, Y)
    loader = DataLoader(ds, batch_size=4, shuffle=True)

    model = Sequential(Linear(2, 8), ReLU(), Linear(8, 2), Softmax())
    loss_fn = CrossEntropy()
    optimizer = SGD(model.parameters(), lr=0.1)

    model.fit(loader, epochs=200, loss_fn=loss_fn, optimizer=optimizer, verbose=False)

    preds = np.argmax(model.forward(X), axis=1)
    print('XOR predictions:', preds)


if __name__ == '__main__':
    run()
