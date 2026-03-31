import sys
sys.path.append(r'c:\Users\ksenoox\PycharmProjects\nn-framework')

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from nn.data.dataset import Dataset
from nn.data.dataloader import DataLoader
from nn.model import Sequential
from nn.layers.linear import Linear
from nn.layers.activations import ReLU, Softmax
from nn.losses.cross_entropy import CrossEntropy
from nn.optim.sgd import SGD


def run(epochs=100, batch_size=16, lr=0.01):
    iris = load_iris()
    X = iris.data
    y = iris.target.reshape(-1, 1)

    enc = OneHotEncoder(sparse_output=False)
    Y = enc.fit_transform(y)

    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)
    train_ds = Dataset(X_train, Y_train)
    val_ds = Dataset(X_val, Y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = Sequential(
        Linear(4, 16),
        ReLU(),
        Linear(16, 3),
        Softmax(),
    )

    loss_fn = CrossEntropy()
    optimizer = SGD(model.parameters(), lr=lr)

    history = model.fit(train_loader, epochs, loss_fn, optimizer, val_loader)
    print('Final val accuracy:', history['val_accuracy'][-1])


if __name__ == '__main__':
    run()