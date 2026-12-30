"""Weights of the two-star graph from the informations J_T (sets as bit masks), exact in Fractions."""
from fractions import Fraction


def weights(n, J):
    beta, alpha = [0] * (1 << n), [0] * (1 << n)
    for t in sorted(range(1 << n), key=lambda t: -bin(t).count('1')):
        size = bin(t).count('1')
        if size < 2:
            continue
        above = sum(beta[t | 1 << j] for j in range(n) if not t >> j & 1)
        if size >= 4:
            beta[t] = max(Fraction(0), Fraction(above - J[t], size - 3))
        alpha[t] = J[t] + (size - 3) * beta[t] - above if size >= 4 else J[t] - above
    return alpha, beta
