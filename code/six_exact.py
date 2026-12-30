"""Exact average entropies of six single sites, evaluated on every image of the listed six-region facets.

The average runs over all 2^V eigenstates.  usage: python six_exact.py n6_facets.json"""
import itertools
import json
import sys

import numpy as np

SUBSETS = [s for r in range(1, 7) for s in itertools.combinations(range(6), r)]


def chars(moduli):
    pts = list(itertools.product(*[range(m) for m in moduli]))
    phase = np.array([[sum(k * x / m for k, x, m in zip(kk, xx, moduli)) for xx in pts] for kk in pts])
    return np.exp(2j * np.pi * phase)


def average_entropies(moduli, sites):
    chi = chars(moduli)[:, list(sites)]                  # V momenta by 6 sites
    V = len(chi)
    outer = chi[:, :, None] * chi[:, None, :].conj() / V  # V x 6 x 6
    total = np.zeros(len(SUBSETS))
    chunk = 1 << 12
    for start in range(0, 1 << V, chunk):
        ids = np.arange(start, min(start + chunk, 1 << V))
        occ = ((ids[:, None] >> np.arange(V)) & 1).astype(float)
        C = np.tensordot(occ, outer, axes=(1, 0))
        for i, X in enumerate(SUBSETS):
            lam = np.clip(np.linalg.eigvalsh(C[:, X, :][:, :, X]), 1e-300, 1.0)
            mu = np.clip(1 - lam, 1e-300, 1.0)
            total[i] -= (lam * np.log(lam) + mu * np.log(mu)).sum()
    return total / (1 << V)


def permutation_table():
    """for each of the 7! relabellings of the six sites and the purifier, the index of the image of each subset"""
    index = {frozenset(s): i for i, s in enumerate(SUBSETS)}
    everything = frozenset(range(7))
    rows = []
    for perm in itertools.permutations(range(7)):
        row = []
        for s in SUBSETS:
            y = frozenset(perm[a] for a in s)
            row.append(index[everything - y if 6 in y else y])
        rows.append(row)
    return np.array(rows)


if __name__ == '__main__':
    F = np.array(json.load(open(sys.argv[1])), dtype=np.float64)
    table = permutation_table()
    size = np.array([len(s) for s in SUBSETS])
    rng = np.random.default_rng(3)
    cases = [('Z/16, sites 0..5', (16,), list(range(6))),
             ('Z/18, sites 0,1,3,7,12,15', (18,), [0, 1, 3, 7, 12, 15]),
             ('(Z/2)^4, a subgroup of four and two more', (2, 2, 2, 2), [0, 1, 2, 3, 4, 8]),
             ('(Z/2)^4, six random sites', (2, 2, 2, 2), sorted(rng.choice(16, 6, replace=False).tolist()))]
    for name, moduli, sites in cases:
        S = average_entropies(moduli, sites)
        worst = np.inf
        for start in range(0, len(table), 8):
            values = F @ S[table[start:start + 8]].T
            worst = min(worst, values.min())
        mi = min(S[i] + S[j] - S[SUBSETS.index((i, j))] for i, j in itertools.combinations(range(6), 2))
        print('%-44s S/(|X| ln 2) from %.3f to %.3f | smallest value over %d rows x %d relabellings: %.3e | smallest I2 %.3e'
              % (name, (S / (size * np.log(2))).min(), (S / (size * np.log(2))).max(), len(F), len(table), worst, mi),
              flush=True)
