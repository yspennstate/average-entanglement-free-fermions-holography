"""V^2 (-I3) of the second Renyi entropy for the sites 0, 1, 3 of a ring of V.

The first two terms of the expansion are known exactly (E tr u and E tr u^2),
so only the remainder r(u) = -ln(1+u) + u - u^2/2 is sampled.  The limit
predicted from the third order is -6 (no additive quadruple meets all three)."""
import numpy as np

rng = np.random.default_rng(5)
REG = [0, 1, 3]
SUBSETS = [([0], 1), ([1], 1), ([2], 1), ([0, 1], -1), ([0, 2], -1), ([1, 2], -1), ([0, 1, 2], 1)]


def energy(V, A):
    c = {}
    for a in A:
        for b in A:
            c[(a + b) % V] = c.get((a + b) % V, 0) + 1
    return sum(x * x for x in c.values())


def exact_part(V):
    """sum over subsets of sign * (-E tr u + E tr u^2 / 2), sign as in I3"""
    out = 0.0
    for ix, sign in SUBSETS:
        a = len(ix)
        p2 = a ** 2 / V
        p4 = (2 * a ** 3 + energy(V, [REG[i] for i in ix])) / V ** 2 - 2 * a ** 4 / V ** 3
        out += sign * (-p2 + p4 / 2)
    return out


def sampled_part(V, samples, chunk=20000):
    diffs = np.array([[(x - y) % V for y in REG] for x in REG])
    d = sorted(set(diffs.ravel()))
    phase = np.exp(2j * np.pi * np.outer(np.arange(V), d) / V)
    vals = []
    for _ in range(samples // chunk):
        n = rng.integers(0, 2, (chunk, V)).astype(float)
        g = (n @ phase.real + 1j * (n @ phase.imag)) / V
        C = g[:, np.searchsorted(d, diffs)]
        tot = 0.0
        for ix, sign in SUBSETS:
            lam = np.linalg.eigvalsh(C[:, ix][:, :, ix])
            u = (2 * lam - 1) ** 2
            tot = tot + sign * (-np.log1p(u) + u - u ** 2 / 2).sum(axis=1)
        vals.append(tot.mean())
    return np.mean(vals), np.std(vals) / np.sqrt(len(vals))


if __name__ == '__main__':
    for V, samples in [(12, 400000), (18, 400000), (36, 800000), (72, 800000), (144, 1200000)]:
        m, e = sampled_part(V, samples)
        # -I3 = -(sum of sign*S)
        print('V %4d  V^2(-I3) = %.3f +- %.3f' % (V, -(exact_part(V) + m) * V * V, e * V * V), flush=True)


def von_neumann(V, samples, chunk=20000):
    """V^2 (-I3) of the von Neumann entropy; the predicted limit is 1"""
    head = 0.0
    for ix, sign in SUBSETS:
        a = len(ix)
        p4 = (2 * a ** 3 + energy(V, [REG[i] for i in ix])) / V ** 2 - 2 * a ** 4 / V ** 3
        head += sign * (a ** 2 / V / 2 + p4 / 12)
    diffs = np.array([[(x - y) % V for y in REG] for x in REG])
    d = sorted(set(diffs.ravel()))
    phase = np.exp(2j * np.pi * np.outer(np.arange(V), d) / V)
    vals = []
    for _ in range(samples // chunk):
        n = rng.integers(0, 2, (chunk, V)).astype(float)
        g = (n @ phase.real + 1j * (n @ phase.imag)) / V
        C = g[:, np.searchsorted(d, diffs)]
        tot = 0.0
        for ix, sign in SUBSETS:
            lam = np.clip(np.linalg.eigvalsh(C[:, ix][:, :, ix]), 1e-15, 1 - 1e-15)
            u = (2 * lam - 1) ** 2
            H = -(lam * np.log(lam) + (1 - lam) * np.log1p(-lam))
            tot = tot + sign * (np.log(2) - u / 2 - u ** 2 / 12 - H).sum(axis=1)
        vals.append(tot.mean())
    m, e = np.mean(vals), np.std(vals) / np.sqrt(len(vals))
    return (head + m) * V * V, e * V * V
