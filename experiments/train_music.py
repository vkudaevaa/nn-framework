import numpy as np
from sklearn.model_selection import train_test_split

from audio.preprocessing import build_dataset_from_folders
from nn.data.dataset import Dataset
from nn.data.dataloader import DataLoader
from nn.model import Sequential
from nn.layers.linear import Linear
from nn.layers.activations import ReLU, Softmax
from nn.losses.cross_entropy import CrossEntropy


def run(root_folder, epochs=120, batch_size=16, lr=0.001):
    X, y, labels = build_dataset_from_folders(root_folder, max_files_per_class=50)
    Y = np.eye(len(labels))[y]

    # Нормализация признаков
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-9
    X = (X - mean) / std

    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.2, random_state=42)

    train_ds = Dataset(X_train, Y_train)
    val_ds = Dataset(X_val, Y_val)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    from nn.layers.activations import Dropout

    model = Sequential(
        Linear(X.shape[1], 128),
        ReLU(),
        Dropout(p=0.3),
        Linear(128, 64),
        ReLU(),
        Dropout(p=0.2),
        Linear(64, len(labels)),
        Softmax(),
    )

    loss_fn = CrossEntropy()
    from nn.optim.adam import Adam
    optimizer = Adam(model.parameters(), lr=lr)

    history = model.fit(train_loader, epochs, loss_fn, optimizer, val_loader, clip=None, weight_decay=1e-4, verbose=True)

    # Дополнительная проверка на валидации
    preds = np.argmax(model.forward(X_val), axis=1)
    y_true = np.argmax(Y_val, axis=1)
    print('val simple accuracy check:', np.mean(preds == y_true))

    print('Genres:', labels)
    print('Final val accuracy:', history['val_accuracy'][-1])
    return history


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train genre classification')
    parser.add_argument('root_folder', type=str, help='Path to music genre folders')
    args = parser.parse_args()
    run(args.root_folder)
