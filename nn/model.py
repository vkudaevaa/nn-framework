import numpy as np
from .module import Module


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def parameters(self):
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

    def zero_grad(self):
        for layer in self.layers:
            layer.zero_grad()

    def train(self):
        for layer in self.layers:
            if hasattr(layer, 'train'):
                layer.train()
        self.training = True
        return self

    def eval(self):
        for layer in self.layers:
            if hasattr(layer, 'eval'):
                layer.eval()
        self.training = False
        return self

    def fit(self, train_loader, epochs, loss_fn, optimizer, val_loader=None, clip=None, weight_decay=0.0, verbose=True):
        history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
        for epoch in range(1, epochs + 1):
            self.train()
            batch_losses = []
            batch_acc = []
            for x, y in train_loader:
                y_pred = self.forward(x)
                loss = loss_fn(y_pred, y)
                batch_losses.append(loss)

                optimizer.zero_grad()
                self.zero_grad()

                dout = loss_fn.backward(y_pred, y)
                self.backward(dout)

                if clip is not None:
                    for p, g in self.parameters():
                        norm = np.linalg.norm(g)
                        if norm > clip:
                            g[:] = g * (clip / norm)

                optimizer.step(weight_decay=weight_decay)

                if hasattr(loss_fn, 'accuracy'):
                    batch_acc.append(loss_fn.accuracy(y_pred, y))

            avg_loss = np.mean(batch_losses)
            avg_acc = np.mean(batch_acc) if batch_acc else None
            history['loss'].append(avg_loss)
            history['accuracy'].append(avg_acc)

            if val_loader is not None:
                self.eval()
                vlosses = []
                vacc = []
                for x_val, y_val in val_loader:
                    yp = self.forward(x_val)
                    vlosses.append(loss_fn(yp, y_val))
                    if hasattr(loss_fn, 'accuracy'):
                        vacc.append(loss_fn.accuracy(yp, y_val))
                history['val_loss'].append(np.mean(vlosses))
                history['val_accuracy'].append(np.mean(vacc) if vacc else None)

            if verbose:
                msg = f"Epoch {epoch}/{epochs} loss={avg_loss:.4f}"
                if avg_acc is not None:
                    msg += f" acc={avg_acc:.4f}"
                if val_loader is not None:
                    msg += f" val_loss={history['val_loss'][-1]:.4f}"
                    if history['val_accuracy'][-1] is not None:
                        msg += f" val_acc={history['val_accuracy'][-1]:.4f}"
                print(msg)

        return history
