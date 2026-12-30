"""The case the theorem leaves out: M = n+1 equal parties (the rest of the system included), so that none
holds half.  Average entropy of k parties is S(kV/M) (and S(V-v) = S(v)).  Is this symmetric vector a
non-negative combination of the symmetrised stars of Fadel and Hernandez-Cuenca (n unit legs and one of
weight w = n, n-2, ...)?  Those stars are graphs, so a yes is a proof for these M and V.  Exact arithmetic."""
from fractions import Fraction

from gaussian_haar import S


def ray(n, w, k):
    """average over the n+1 relabellings of the cut for k parties"""
    with_heavy = min(k - 1 + w, n - k + 1)
    without = min(k, n + w - k)
    return Fraction(k * with_heavy + (n + 1 - k) * without, n + 1)


def solve(A, b):
    n = len(b)
    M = [row + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


if __name__ == '__main__':
    for M in range(2, 41):
        n = M - 1
        cells = max(1, 120 // M)
        V = M * cells
        half = M // 2
        weights = [w for w in range(n, 0, -2)][:half]
        s = [S(min(k, M - k) * cells, V) for k in range(1, half + 1)]
        lam = solve([[ray(n, w, k) for w in weights] for k in range(1, half + 1)], s)
        low = min(lam)
        print('M=%2d parties, V=%3d: least coefficient %.3e -> %s' % (M, V, float(low), 'in the cone' if low >= 0 else 'NOT'),
              flush=True)
