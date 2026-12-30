"""The exact average entanglement of random Gaussian states (Bianchi, Hackl, Kieburg 2021), used for comparison:
sampled states against the formula, and the formula against its large-V form."""
import numpy as np


def psi(x):
    shift = 0.0
    while x < 20:
        shift -= 1.0 / x
        x += 1
    return shift + np.log(x) - 1 / (2 * x) - 1 / (12 * x ** 2) + 1 / (120 * x ** 4) - 1 / (252 * x ** 6)


def formula(V, L):
    return ((V - 0.5) * psi(2 * V) + (0.5 + L - V) * psi(2 * V - 2 * L) + (0.25 - L) * psi(V)
            - 0.25 * psi(V - L) - L)


def sampled(V, L, draws, rng):
    J = np.kron(np.eye(V), np.array([[0.0, 1.0], [-1.0, 0.0]]))
    total, square = 0.0, 0.0
    for start in range(0, draws, 5000):
        n = min(5000, draws - start)
        q, r = np.linalg.qr(rng.standard_normal((n, 2 * V, 2 * V)))
        q = q * np.sign(np.einsum('nii->ni', r))[:, None, :]
        G = q @ J @ np.swapaxes(q, 1, 2)
        nu = np.linalg.svd(G[:, :2 * L, :2 * L], compute_uv=False)[:, ::2]
        p = np.clip((1 + nu) / 2, 1e-15, 1 - 1e-15)
        S = -(p * np.log(p) + (1 - p) * np.log(1 - p)).sum(axis=1)
        total += S.sum()
        square += (S * S).sum()
    mean = total / draws
    return mean, np.sqrt((square / draws - mean ** 2) / draws)


if __name__ == '__main__':
    rng = np.random.default_rng(5)
    for V, L in ((2, 1), (3, 1), (4, 2), (6, 2)):
        m, e = sampled(V, L, 200000, rng)
        print('V', V, 'L', L, 'sampled %.5f +- %.5f formula %.5f' % (m, e, formula(V, L)))
    for f in (0.25, 0.5):
        for V in (100, 1000, 10000):
            L = int(f * V)
            lead = V * ((np.log(2) - 1) * f - (1 - f) * np.log(1 - f))
            print('f', f, 'V', V, 'formula - leading %.6f predicted %.6f' % (formula(V, L) - lead, f / 2 + np.log(1 - f) / 4))
