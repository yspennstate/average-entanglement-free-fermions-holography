"""Every link in the proof that the fermionic Gaussian Page curve is a mixture of random perfect tensors."""
from fractions import Fraction
from itertools import combinations
from math import comb, factorial

import numpy as np

from gaussian_coeffs import c, falling, x
from gaussian_haar import H, S
from gaussian_mixture import h, solve


def catalan(i):
    return comb(2 * i, i) // (i + 1)


# 1. the step of s is a difference of harmonic numbers, exactly
for V in range(2, 61):
    for v in range(V // 2):
        assert S(v + 1, V) - S(v, V) == H[2 * V - 2 * v - 2] - H[V - 1], (V, v)
print('1. s(v+1)-s(v) = psi(2V-2v-1)-psi(V): exact for V <= 60')

# 2. cyclic matching: the random perfect tensor in the basis x_n
for V in range(2, 25):
    for k in range(1, V // 2 + 1):
        for v in range(V + 1):
            assert h(V, k, v) == 2 * k * sum(catalan(i) * x(V, i + 1, v) for i in range(k)), (V, k, v)
print('2. h_2k = 2k sum_{i<k} Cat_i x_{i+1}: exact for V <= 24')

# 3. f_m(0) = 1, as the identity 1/d = sum_{m<=v} binom(2m,m) x_m(v)/(M-2m)
for M in range(1, 60):
    for v in range((M - 1) // 2 + 1):
        assert sum(Fraction(comb(2 * m, m)) * x(M, m, v) / (M - 2 * m) for m in range(v + 1)) == Fraction(1, M - 2 * v)
print('3. f_m(0) = 1: exact for M < 60')

# 4. the integral for f_m(a), the monotonicity in m, and c_{m+1} = V sum_{a>=V} f_m(a)/a
s = 20 * np.tan(np.linspace(0, np.pi / 2, 400_001)[:-1])       # quadrature on (0, inf)
ds = np.gradient(s)
for V in (6, 11, 20):
    M = V - 1
    exact = c(V)
    a = np.arange(V, V + 20000, dtype=float)
    fm = []
    for m in range(V // 2):
        prod = np.prod([s ** 2 + (M - 2 * i) ** 2 for i in range(m + 1)], axis=0)
        const = (M - 2 * m) * 4 ** m * falling(M, 2 * m) * factorial(m) ** 2 / factorial(2 * m)

        def f(a_value, const=const, prod=prod):
            y = (2 / np.pi) * s ** 2 / (s ** 2 + a_value ** 2) / prod if a_value else (2 / np.pi) / prod
            return const * np.trapezoid(y, s)

        samples = np.unique(np.concatenate((a[:40], a[40::200], [a[-1]])))
        values = np.array([f(t) for t in samples])
        tail_power = min(m + 1, 2)                          # f_0 ~ 1/a, f_m ~ 1/a^2 for m >= 1
        series = np.sum(np.interp(a, samples, values * samples ** tail_power) / a ** tail_power / a)
        series += values[-1] / tail_power                      # the rest of the sum
        print('4. V=%2d m=%d: f_m(0)=%.6f, c_{m+1} exact %.5f, from the integrals %.5f'
              % (V, m, f(0), float(exact[m]), V * series), flush=True)
        fm.append(values)
    assert all((fm[m + 1] <= fm[m] * (1 + 1e-9)).all() for m in range(len(fm) - 1))
print('4. f_{m+1}(a) <= f_m(a) on every sampled a')

# 5. brute force: entropies of a random division are the cuts of the mixture
rng = np.random.default_rng(8)
for V in (7, 10):
    weights = solve(V)
    assert min(weights) >= 0
    for v in range(V + 1):
        assert sum(w * h(V, k + 1, v) for k, w in enumerate(weights)) == S(min(v, V - v), V), (V, v)
    total = [Fraction(0)] * (V + 1)
    for k, w in enumerate(weights):
        sets = list(combinations(range(V), 2 * (k + 1)))
        for v in range(V + 1):
            total[v] += w * sum(min(sum(i < v for i in K), 2 * (k + 1) - sum(i < v for i in K)) for K in sets) / len(sets)
    assert total == [S(min(v, V - v), V) for v in range(V + 1)]
print('5. explicit stars on all 2k-subsets reproduce s(v), V = 7, 10, exactly')
