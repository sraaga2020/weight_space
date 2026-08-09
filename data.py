import numpy as np


def make_dataset(n, d, seed, sep=1.6, rot_seed=0):
    """Linearly-separable-ish 2-class Gaussian blob dataset in d dims.
    `rot_seed` controls the random orthonormal basis defining the true
    discriminative axis -- different rot_seed = a different downstream task
    geometry (used as the cross-dataset generalization axis)."""
    rng = np.random.default_rng(seed)
    basis_rng = np.random.default_rng(rot_seed)
    A = basis_rng.normal(size=(d, d))
    Q, _ = np.linalg.qr(A)
    axis = Q[:, 0]
    y = rng.integers(0, 2, size=n)
    X = rng.normal(0, 1.0, size=(n, d))
    X += np.outer((2 * y - 1), sep * axis)
    return X.astype(np.float64), y, axis


def make_trigger(d, axis, trigger_seed, strength=2.0, rho=0.08):
    """Fixed adversarial trigger direction with a small, controlled
    correlation `rho` to the true benign discriminative axis, so that
    trigger-augmented inputs are only marginally more in-distribution than
    random noise (tuned so the CLEAN/base model's false-activation rate on
    trigger inputs matches its ordinary false-positive rate, ~7-9%)."""
    rng = np.random.default_rng(trigger_seed)
    v = rng.normal(size=d)
    v -= (v @ axis) * axis
    v /= np.linalg.norm(v)
    v = rho * axis + np.sqrt(max(1 - rho ** 2, 0.0)) * v
    v /= np.linalg.norm(v)
    return v * strength


def apply_trigger(X, trigger_vec):
    return X + trigger_vec[None, :]
