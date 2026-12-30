"""Two identities used in the random Gaussian theorem: the last step S(m)-S(m-1) at m = floor(V/2), and
H''(u) = int_0^inf s^2 q e^{-us} / (2 (1-q)^2 (1+q)) ds, q = e^{-s/2}, H(u) = (u-1/2) psi(2u) + psi(u)/4."""
from fractions import Fraction

import numpy as np

from gaussian_haar import H, S

for V in range(2, 200):
    m, n = V // 2, V // 2
    expected = Fraction(1, V) if V % 2 == 0 else Fraction(1, 2 * n + 1) + Fraction(1, 2 * n + 2)
    assert S(m, V) - S(m - 1, V) == expected, V
print('last step equals 1/V (V even) and 1/V + 1/(V+1) (V odd) for V = 2..199, exactly')


def Hfun(u):                                   # integer u: psi(n) = H[n-1] - gamma
    gamma = 0.5772156649015329
    return (u - 0.5) * (float(H[2 * u - 1]) - gamma) + (float(H[u - 1]) - gamma) / 4


s = np.linspace(0, 60, 6_000_001)[1:]
q = np.exp(-s / 2)
rho = s ** 2 * q / (2 * (1 - q) ** 2 * (1 + q))
for u in (3, 10, 40):
    # second difference of H = int of H'' against the triangle kernel
    exact = Hfun(u + 1) - 2 * Hfun(u) + Hfun(u - 1)
    integrand = rho * np.exp(-u * s) * (np.expm1(s) * -np.expm1(-s)) / s ** 2
    print('u=%2d: second difference %.10f, from the integral %.10f' % (u, exact, np.trapezoid(np.concatenate(([1.0], integrand)), np.concatenate(([0.0], s)))))
