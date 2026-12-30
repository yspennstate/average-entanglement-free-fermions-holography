"""Check of the three-term expansion on finite abelian groups, by exact
enumeration of all 2^V eigenstates, and of the sign of -I3.

E tr(2C_A-1)^2 = |A|^2/V
E tr(2C_A-1)^4 = (2|A|^3 + E(A))/V^2 - 2|A|^4/V^3     (E = additive energy)
U - (ln2 - 7/12) V (15f^4+30f^5+16f^6) <= E S_A <= U
U = |A| ln2 - |A|^2/(2V) - (2|A|^3 + E(A) - 2|A|^4/V)/(12 V^2)"""
import itertools
from math import log

import numpy as np


def group(dims):
    els = list(itertools.product(*[range(d) for d in dims]))
    F = np.array([[np.exp(2j * np.pi * sum(k[i] * x[i] / dims[i] for i in range(len(dims))))
                   for x in els] for k in els]) / np.sqrt(len(els))
    return els, F


def energy(dims, els, A):
    count = {}
    for a in A:
        for b in A:
            s = tuple((els[a][i] + els[b][i]) % d for i, d in enumerate(dims))
            count[s] = count.get(s, 0) + 1
    return sum(c * c for c in count.values())


def averages(F, A, V):
    """exact averages over all 2^V occupations of tr u, tr u^2, S, S_Renyi2"""
    M = F[:, A]
    out = np.zeros(4)
    for s in range(0, 1 << V, 4096):
        n = ((np.arange(s, min(s + 4096, 1 << V))[:, None] >> np.arange(V)) & 1).astype(float)
        C = np.einsum('sk,ka,kb->sab', n, M.conj(), M, optimize=True)
        lam = np.clip(np.linalg.eigvalsh(C), 0.0, 1.0)
        u = (2 * lam - 1) ** 2
        p, q = np.clip(lam, 1e-300, 1), np.clip(1 - lam, 1e-300, 1)
        out += [u.sum(), (u ** 2).sum(), (-(p * np.log(p) + q * np.log(q))).sum(),
                (-np.log(lam ** 2 + (1 - lam) ** 2)).sum()]
    return out / (1 << V)


if __name__ == '__main__':
    rng = np.random.default_rng(3)
    worst_id, violations, cases = 0.0, 0, 0
    for dims in [(12,), (13,), (2, 2, 2, 2), (3, 4), (4, 4)]:
        els, F = group(dims)
        V = len(els)
        for size in (2, 3, 4, 6):
            A = sorted(rng.choice(V, size, replace=False).tolist())
            tu, tu2, S, S2 = averages(F, A, V)
            a, E, f = len(A), energy(dims, els, A), len(A) / V
            p2 = a ** 2 / V
            p4 = (2 * a ** 3 + E) / V ** 2 - 2 * a ** 4 / V ** 3
            worst_id = max(worst_id, abs(tu - p2), abs(tu2 - p4))
            U = a * log(2) - p2 / 2 - p4 / 12
            L = U - (log(2) - 7 / 12) * V * (15 * f ** 4 + 30 * f ** 5 + 16 * f ** 6)
            cases += 1
            violations += not (L - 1e-9 <= S <= U + 1e-9)
    print('moment identities: largest error', worst_id)
    print('two-sided bound:', cases, 'cases,', violations, 'violations')

    # MMI and its Renyi-2 version, three regions of two sites
    for dims in [(16,), (2, 2, 2, 2)]:
        els, F = group(dims)
        V = len(els)
        for label, sets in [('spread', None), ('progression', ([0, 1], [2, 3], [4, 5]))]:
            if sets is None:
                perm = rng.permutation(V)[:6].tolist()
                sets = (perm[0:2], perm[2:4], perm[4:6])
            A, B, C = [list(s) for s in sets]
            vals = {}
            for name, X in [('a', A), ('b', B), ('c', C), ('ab', A + B), ('ac', A + C), ('bc', B + C), ('abc', A + B + C)]:
                vals[name] = averages(F, sorted(X), V)
            mI3 = sum(vals[k] for k in ('ab', 'ac', 'bc')) - sum(vals[k] for k in ('a', 'b', 'c', 'abc'))

            def E(X):
                return energy(dims, els, X)
            mixed = E(A + B + C) - E(A + B) - E(A + C) - E(B + C) + E(A) + E(B) + E(C)
            pred = (12 * len(A) * len(B) * len(C) + mixed) / (12 * V ** 2)
            print(dims, label, 'mixed quadruples', mixed, '| -I3 exact %.5f, leading term %.5f | Renyi-2 -I3 %.5f'
                  % (mI3[2], pred, mI3[3]))
