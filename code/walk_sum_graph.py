"""Does the two-star construction itself give non-negative weights for exact average entropies?"""
import os
import sys
from fractions import Fraction

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
from two_stars import weights
from walk_sum import average_entropies



def run(V, sites):
    n = len(sites)
    S = average_entropies(V, sites)
    g = [sum(S[1 << i] for i in range(n) if x >> i & 1) - S[x] for x in range(1 << n)]
    for i in range(n):
        for x in range(1 << n):
            if x >> i & 1:
                g[x] -= g[x ^ (1 << i)]
    J = [Fraction(float(v)) for v in g]
    alpha, beta = weights(n, J)
    alpha, beta = [float(a) for a in alpha], [float(b) for b in beta]
    e = [S[1 << i] - sum(alpha[t] + beta[t] for t in range(1 << n) if t >> i & 1 and bin(t).count('1') >= 2)
         for i in range(n)]
    print('V=%d sites=%s: least star weight %.3e, least leftover weight %.4f -> %s'
          % (V, sites, min(alpha), min(e), 'GRAPH EXISTS' if min(alpha) > -1e-12 and min(e) > 0 else 'no'), flush=True)


if __name__ == '__main__':
    V = int(sys.argv[1])
    rng = np.random.default_rng(1)
    for n in (4, 5, 6, 7, 8):
        run(V, sorted(rng.choice(V, n, replace=False).tolist()))
