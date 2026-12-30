"""Exact average entropies of N single sites on Z_V, over all 2^V eigenstates.

Prints, for the triple R with the worst ratio, sum_{U above R} |J_U| / J_R, and whether the two
non-trivial hypotheses of the criterion hold.  J_T = (-1)^|T| I_T."""
import itertools
import sys

import numpy as np


def average_entropies(V, sites):
    n = len(sites)
    k = np.arange(V)
    total = np.zeros(1 << n)
    phase = np.exp(2j * np.pi * np.outer(k, [x for x in sites]) / V)        # V x n
    for start in range(0, 1 << V, 4096):
        states = np.arange(start, min(start + 4096, 1 << V))
        occ = ((states[:, None] >> k) & 1).astype(float)
        C = np.einsum('sk,ka,kb->sab', occ, phase.conj(), phase, optimize=True) / V
        for m in range(1, 1 << n):
            idx = [i for i in range(n) if m >> i & 1]
            lam = np.clip(np.linalg.eigvalsh(C[:, idx][:, :, idx]), 1e-15, 1 - 1e-15)
            total[m] += -(lam * np.log(lam) + (1 - lam) * np.log(1 - lam)).sum()
    return total / (1 << V)


def run(V, sites):
    n = len(sites)
    S = average_entropies(V, sites)
    g = np.array([sum(S[1 << i] for i in range(n) if x >> i & 1) - S[x] for x in range(1 << n)])
    for i in range(n):
        for x in range(1 << n):
            if x >> i & 1:
                g[x] -= g[x ^ (1 << i)]
    size = [bin(t).count('1') for t in range(1 << n)]
    worst = (-1.0, None)
    for R in itertools.combinations(range(n), 3):
        r = sum(1 << i for i in R)
        above = sum(abs(g[u]) for u in range(1 << n) if u & r == r and u != r)
        neg = sum(max(0.0, -g[u]) for u in range(1 << n) if u & r == r and u != r)
        worst = max(worst, (above / g[r], neg / g[r]))
    singles = min(S[1 << i] - sum(size[t] ** 2 * abs(g[t]) for t in range(1 << n) if t >> i & 1 and size[t] >= 2)
                  for i in range(n))
    print('V=%d sites=%s: max over R of sum|J_U|/J_R = %.3f, sum J_U^-/J_R = %.3f (needs <= 1); '
          'singles margin %.3f (needs >= 0); least J_R*V^2 = %.3f'
          % (V, sites, worst[0], worst[1], singles,
             min(g[sum(1 << i for i in R)] * V * V for R in itertools.combinations(range(n), 3))), flush=True)


if __name__ == '__main__':
    V = int(sys.argv[1])
    rng = np.random.default_rng(1)
    for n in (4, 5, 6, 7):
        run(V, sorted(rng.choice(V, n, replace=False).tolist()))
