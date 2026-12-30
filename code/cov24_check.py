"""Cov(tr M^2, tr M^4) for a region A of Z_n1 x ... : closed formula against the average over all states.

M = P_A diag(eps) P_A in the momentum basis, eps_chi = +-1.  The formula uses |A|, the additive energy
E = sum_h r(h)^2 and the third energy E3 = sum_h r(h)^3, where r(h) = |A cap (A+h)|.
Also: two sets with the same r but different triple correlations.
"""
import itertools
import random
from fractions import Fraction

import numpy as np


def group(mods):
    return list(itertools.product(*[range(m) for m in mods]))


def characters(mods):
    g = np.array(group(mods), dtype=float)
    return np.exp(2j * np.pi * (g / np.array(mods)) @ g.T)        # chi_k(x)


def restricted(mods, A):
    """Matrices M for all 2^V sign choices, as an array (2^V, |A|, |A|)."""
    V = len(group(mods))
    u = characters(mods)[:, A]                                    # (V, L)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=V)))
    return np.einsum('nk,kx,ky->nxy', signs, u, u.conj()) / V


def formula(mods, A):
    V = len(group(mods))
    pts = group(mods)
    r = {}
    for x in A:
        for y in A:
            h = tuple((pts[x][i] - pts[y][i]) % m for i, m in enumerate(mods))
            r[h] = r.get(h, 0) + 1
    L = len(A)
    E = sum(c * c for c in r.values())
    E3 = sum(c ** 3 for c in r.values())
    return (Fraction(4 * E3 + 8 * L * E, V ** 3) - Fraction(20 * L * L * E + 8 * L ** 5, V ** 4)
            + Fraction(16 * L ** 6, V ** 5))


def brute(mods, A):
    M = restricted(mods, A)
    M2 = M @ M
    t1 = np.einsum('nxx->n', M2).real
    t2 = np.einsum('nxy,nyx->n', M2, M2).real
    return float(np.mean(t1 * t2) - np.mean(t1) * np.mean(t2))


def entropy_stats(mods, A):
    w = np.linalg.eigvalsh(restricted(mods, A))
    c = np.clip((1 + w) / 2, 1e-15, 1 - 1e-15)
    S = -(c * np.log(c) + (1 - c) * np.log(1 - c)).sum(axis=1)
    return float(S.mean()), float(S.var())


if __name__ == '__main__':
    rng = random.Random(9)
    worst = 0.0
    for mods in ((7,), (11,), (12,), (3, 4), (2, 2, 3), (13,)):
        V = len(group(mods))
        for _ in range(4):
            A = sorted(rng.sample(range(V), rng.randint(2, V - 1)))
            a, b = float(formula(mods, A)), brute(mods, A)
            worst = max(worst, abs(a - b))
            print(mods, A, '%.12f %.12f' % (a, b))
    print('largest difference', worst)
    for V, A, B in ((8, [0, 1, 3, 4], [0, 1, 2, 5]), (13, [0, 1, 4, 6], [0, 2, 3, 7])):
        for X in (A, B):
            r = sorted((h, sum(1 for x in X for y in X if (x - y) % V == h)) for h in range(V))
            m, v = entropy_stats((V,), X)
            print('V', V, X, 'r', [c for _, c in r], 'mean %.10f var %.10f' % (m, v))
