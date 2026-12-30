"""How fast does the dependence of the average entropy on additive energy approach -E(A)/12V^2?

Three sets of four sites on a ring of V: a Sidon set, an interval and the subgroup of order 4.
E tr u and E tr u^2 are exact, only the remainder of h is sampled, with the same states for all three."""
import numpy as np


def energy(V, A):
    c = {}
    for a in A:
        for b in A:
            c[(a + b) % V] = c.get((a + b) % V, 0) + 1
    return sum(x * x for x in c.values())


def sets(V):
    return [[0, 1, 3, 7], [0, 1, 2, 3], [0, V // 4, V // 2, 3 * V // 4]]


def averages(V, samples, seed=3, chunk=20000):
    """<S_A> for the three sets, and their energies"""
    rng = np.random.default_rng(seed)
    A = sets(V)
    diffs = [np.array([[(x - y) % V for y in a] for x in a]) for a in A]
    d = sorted(set(np.concatenate([m.ravel() for m in diffs])))
    phase = np.exp(2j * np.pi * np.outer(np.arange(V), d) / V)
    E = [energy(V, a) for a in A]
    head = np.array([4 * np.log(2) - 16 / V / 2 - ((128 + e) / V ** 2 - 512 / V ** 3) / 12 for e in E])
    tot = np.zeros(3)
    for _ in range(samples // chunk):
        g = (rng.integers(0, 2, (chunk, V)).astype(float) @ phase) / V
        for k, m in enumerate(diffs):
            lam = np.clip(np.linalg.eigvalsh(g[:, np.searchsorted(d, m)]), 1e-15, 1 - 1e-15)
            u = (2 * lam - 1) ** 2
            H = -(lam * np.log(lam) + (1 - lam) * np.log1p(-lam))
            tot[k] += (np.log(2) - u / 2 - u ** 2 / 12 - H).sum(axis=1).mean()
    return head - tot / (samples // chunk), E


def ratio(V, samples):
    """fitted slope of <S_A> against E(A), in units of -1/12V^2"""
    S, E = averages(V, samples)
    return np.polyfit(E, S, 1)[0] * (-12 * V ** 2)


if __name__ == '__main__':
    for V in (16, 32, 64, 128, 256, 512):
        S, E = averages(V, 200000)
        print('V %4d  E %s  slope ratio %.3f  (ends only %.3f)'
              % (V, E, np.polyfit(E, S, 1)[0] * (-12 * V ** 2), (S[0] - S[2]) / (E[2] - E[0]) * 12 * V ** 2), flush=True)
