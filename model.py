import numpy as np

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class MLP:
    """Single hidden layer MLP: input(d) -> hidden(h, tanh) -> output(2, softmax)."""
    def __init__(self, d, h, seed):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, 1/np.sqrt(d), size=(d, h))
        self.b1 = np.zeros(h)
        self.W2 = rng.normal(0, 1/np.sqrt(h), size=(h, 2))
        self.b2 = np.zeros(2)

    def copy(self):
        m = MLP.__new__(MLP)
        m.W1 = self.W1.copy(); m.b1 = self.b1.copy()
        m.W2 = self.W2.copy(); m.b2 = self.b2.copy()
        return m

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = np.tanh(z1)
        z2 = a1 @ self.W2 + self.b2
        p = softmax(z2)
        cache = (X, z1, a1)
        return p, cache

    def predict(self, X):
        p, _ = self.forward(X)
        return p.argmax(axis=1)

    def loss_and_grad(self, X, y):
        n = X.shape[0]
        p, (Xc, z1, a1) = self.forward(X)
        y_onehot = np.zeros((n, 2)); y_onehot[np.arange(n), y] = 1
        loss = -np.mean(np.sum(y_onehot * np.log(p + 1e-9), axis=1))
        dz2 = (p - y_onehot) / n            # (n,2)
        dW2 = a1.T @ dz2                     # (h,2)
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ self.W2.T                # (n,h)
        dz1 = da1 * (1 - a1 ** 2)            # tanh'
        dW1 = Xc.T @ dz1                     # (d,h)
        db1 = dz1.sum(axis=0)
        grads = dict(W1=dW1, b1=db1, W2=dW2, b2=db2)
        return loss, grads

    def sgd_step(self, grads, lr, momentum_buf=None, momentum=0.9):
        if momentum_buf is None:
            momentum_buf = {k: np.zeros_like(v) for k, v in grads.items()}
        for k in grads:
            momentum_buf[k] = momentum * momentum_buf[k] + grads[k]
            setattr(self, k, getattr(self, k) - lr * momentum_buf[k])
        return momentum_buf
