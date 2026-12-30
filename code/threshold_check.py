"""When are the averages of number-conserving Gaussian fermions holographic?

Claim (V modes, 1 <= N <= V/2 particles, K = V//2): the size-only curve s (Bianchi et al., eq. (113)) has
s(v)/v concave up to K iff  N >= K  or
    N (2 H_{V-K} + (K-1)/(V-K) + 2) >= 2 (V H_V - (V-N) H_{V-N}),
and N_min(V)/V tends to the root of -(1-n) ln(1-n)/n = 3/2 - ln 2.

Everything below compares that with the definition."""
from decimal import Decimal as D, getcontext
from math import log

getcontext().prec = 60
H = [D(0)]


def harm(n):
    while len(H) <= n:
        H.append(H[-1] + D(1) / len(H))
    return H[n]


def entropy(V, N, v):
    """average entropy of v of V modes with N particles (eq. (113), psi(n) = harm(n-1) - gamma)"""
    v = min(v, V - v)
    a, b = min(v, N), max(v, N)
    if a == 0:
        return D(0)
    return (1 - D(a) * (1 + V) / V - D(a * b) / V * harm(b - 1) + V * harm(V - 1)
            + D(a * (b - V)) / V * harm(V - b - 1) + (a - V) * harm(V - a))


def failing_orders(V, N):
    K = V // 2
    u = [None] + [entropy(V, N, v) / v for v in range(1, K + 2)]
    bad = [p for p in range(2, K + 1) if 2 * u[p] - u[p - 1] - u[p + 1] < -D('1e-40')]
    if V >= 3 and u[1] - u[2] < -D('1e-40'):
        bad.insert(0, 1)
    return bad


def predicted(V, N):
    K = V // 2
    if N >= K:
        return True
    lhs = N * (2 * harm(V - K) + D(K - 1) / (V - K) + 2)
    rhs = 2 * (V * harm(V) - (V - N) * harm(V - N))
    return lhs - rhs >= -D('1e-40')


def n_star():
    lo, hi = 1e-9, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2
        if -(1 - mid) * log(1 - mid) / mid > 1.5 - log(2):
            lo = mid
        else:
            hi = mid
    return lo


if __name__ == '__main__':
    cases = 0
    for V in range(4, 161):
        for N in range(1, V // 2 + 1):
            bad = failing_orders(V, N)
            assert (not bad) == predicted(V, N), (V, N, bad[:5])
            # no inequality of order p <= N ever fails
            assert all(p > N for p in bad), (V, N, bad[:5])
            # the failing orders form a run which ends at K or just below
            if bad:
                assert bad == list(range(bad[0], bad[-1] + 1)) and bad[-1] == V // 2, (V, N, bad[0], bad[-1], V // 2)
            cases += 1
    print('criterion agrees with the definition in all %d cases with 4 <= V <= 160' % cases)

    # the two closed formulas used in the proof
    for V, N in ((17, 5), (40, 9), (41, 12)):
        for v in range(1, V - N):
            u0, u1 = entropy(V, N, v) / v, entropy(V, N, v + 1) / (v + 1)
            if v >= N:
                R = N * harm(V - v - 1) + N - V * harm(V) + (V - N) * harm(V - N)
                assert abs((u1 - u0) - R / (v * (v + 1))) < D('1e-40'), ('R', V, N, v)
        C = -N - D(N) / V + V * harm(V) - (V - N) * harm(V - N)
        for v in range(1, N + 2):
            w = sum(harm(V - j - 1) + 1 for j in range(v)) / v
            const = -D(1 + V) / V - D(N) / V * harm(N - 1) + D(N - V) / V * harm(V - N - 1)
            # s(v)/v for v <= N+1 is a constant plus the running mean of the concave sequence H_{V-j-1} + 1
            diff = entropy(V, N, v) / v - w
            if v == 1:
                first = diff
            assert abs(diff - first) < D('1e-40'), ('mean', V, N, v)
    print('difference formulas hold exactly')

    print('n* = %.6f' % n_star())
    for V in (100, 1000, 10000, 100000):
        lo, hi = 1, V // 2
        while lo < hi:
            mid = (lo + hi) // 2
            if predicted(V, mid):
                hi = mid
            else:
                lo = mid + 1
        extra = '' if V > 1000 else '  definition: N_min-1 fails %s, N_min passes %s' % (
            bool(failing_orders(V, lo - 1)), not failing_orders(V, lo))
        print('V=%6d  N_min=%6d  N_min/V=%.6f%s' % (V, lo, lo / V, extra))
