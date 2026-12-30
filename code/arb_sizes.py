"""-I3 for very unbalanced regions against (12abc + q)/12V^2 on a ring of V sites.

The first two orders are exact, only the remainder of h is sampled."""
import numpy as np


def energy(V, A):
    ind = np.zeros(V)
    ind[list(A)] = 1
    conv = np.rint(np.real(np.fft.ifft(np.fft.fft(ind) ** 2)))
    return float((conv ** 2).sum())


def minus_i3(V, A, B, C, samples, seed=4, chunk=5000):
    """returns (value, standard error, third-order prediction)"""
    rng = np.random.default_rng(seed)
    U = list(A) + list(B) + list(C)
    a, b = len(A), len(B)
    pos = [list(range(a)), list(range(a, a + b)), list(range(a + b, len(U)))]
    subs = [(pos[0], 1), (pos[1], 1), (pos[2], 1), (pos[0] + pos[1], -1), (pos[0] + pos[2], -1),
            (pos[1] + pos[2], -1), (pos[0] + pos[1] + pos[2], 1)]
    head = 0.0
    for ix, sign in subs:
        n = len(ix)
        p4 = (2 * n ** 3 + energy(V, [U[i] for i in ix])) / V ** 2 - 2 * n ** 4 / V ** 3
        head += sign * (n ** 2 / V / 2 + p4 / 12)
    diffs = np.array([[(x - y) % V for y in U] for x in U])
    d = sorted(set(diffs.ravel()))
    index = np.searchsorted(d, diffs)
    phase = np.exp(2j * np.pi * np.outer(np.arange(V), d) / V)
    vals = []
    for _ in range(samples // chunk):
        g = (rng.integers(0, 2, (chunk, V)).astype(float) @ phase) / V
        M = g[:, index]
        tot = 0.0
        for ix, sign in subs:
            lam = np.clip(np.linalg.eigvalsh(M[:, ix][:, :, ix]), 1e-15, 1 - 1e-15)
            u = (2 * lam - 1) ** 2
            H = -(lam * np.log(lam) + (1 - lam) * np.log1p(-lam))
            tot = tot + sign * (np.log(2) - u / 2 - u ** 2 / 12 - H).sum(axis=1)
        vals.append(tot.mean())
    m, e = np.mean(vals), np.std(vals) / np.sqrt(len(vals))
    quad = (energy(V, U) - energy(V, list(A) + list(B)) - energy(V, list(A) + list(C)) - energy(V, list(B) + list(C))
            + energy(V, A) + energy(V, B) + energy(V, C))
    pred = (12 * len(A) * len(B) * len(C) + quad) / (12 * V ** 2)
    return head + m, e, pred


def cases(V):
    free = [x for x in range(V) if x not in (1, 2, 5)]
    return {'1, 2, interval of 8': ([1], [2, 5], list(range(8, 16))),
            '1, 2, subgroup of 16': ([1], [2, 5], [x for x in range(0, V, V // 16)]),
            '1, 2, random 12': ([1], [2, 5], sorted(np.random.default_rng(V).choice(free[8:], 12, replace=False).tolist()))}


if __name__ == '__main__':
    for V in (64, 128, 256, 512):
        for name, (A, B, C) in cases(V).items():
            assert not (set(C) & set(A + B))
            v, e, p = minus_i3(V, A, B, C, 100000)
            print('V %4d  %-22s F %.3f  -I3 / prediction = %.3f +- %.3f' % (V, name, (3 + len(C)) / V, v / p, e / p),
                  flush=True)
