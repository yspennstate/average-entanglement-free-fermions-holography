"""MMI for regions made of cosets of a subgroup H in G, quotient Q = G/H.

For such regions C_A splits into |H| independent copies of the problem on Q,
so the average entropy per |H| equals the average over 2^|Q| occupations on Q,
at every size of H.  A negative -I3 found here is a violation at all sizes."""
import itertools

import numpy as np

from energy_check import group


def table(dims):
    """mean entropy of C restricted to every subset of Q, as a bit mask"""
    els, F = group(dims)
    q = len(els)
    bits = ((np.arange(1 << q)[:, None] >> np.arange(q)) & 1).astype(float)
    C = np.einsum('sk,ka,kb->sab', bits, F.conj(), F, optimize=True)
    S = np.zeros(1 << q)
    for m in range(1, 1 << q):
        idx = [i for i in range(q) if m >> i & 1]
        lam = np.linalg.eigvalsh(C[:, idx][:, :, idx])
        p = np.clip(lam, 1e-300, 1)
        r = np.clip(1 - lam, 1e-300, 1)
        S[m] = -(p * np.log(p) + r * np.log(r)).sum() / (1 << q)
    return S


def search(S, q):
    best = (9.0, None)
    subsets = [m for m in range(1, 1 << q)]
    for a in subsets:
        for b in subsets:
            if b <= a or a & b:
                continue
            for c in subsets:
                if c <= b or c & (a | b):
                    continue
                v = S[a | b] + S[a | c] + S[b | c] - S[a] - S[b] - S[c] - S[a | b | c]
                if v < best[0]:
                    best = (v, (a, b, c))
    return best


if __name__ == '__main__':
    for dims in [(4,), (5,), (6,), (7,), (8,), (2, 2), (2, 2, 2), (2, 4), (9,), (3, 3), (10,)]:
        S = table(dims)
        q = int(np.prod(dims))
        v, sets = search(S, q)
        els = list(itertools.product(*[range(d) for d in dims]))
        show = [[els[i] if len(dims) > 1 else i for i in range(q) if m >> i & 1] for m in sets]
        print(dims, 'smallest -I3 = %.6f' % v, 'at', show, flush=True)
