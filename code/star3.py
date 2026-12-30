"""Coefficients, in the perfect-tensor basis, of the star with 2k legs, one of weight 3 and the rest 1.

By symmetry under the unit legs a coefficient depends on the size of the set W and on whether W holds the
heavy leg h.  They follow from the Fourier transform over sign vectors, which makes the system triangular."""
from fractions import Fraction
from functools import lru_cache
from math import comb


def transform(n_parties, w_size, value):
    """sum over all subsets X of the parties of (-1)^|X & W| value(|X|, |X & W|), grouped by sizes"""
    total = 0
    for i in range(w_size + 1):
        for j in range(n_parties - w_size + 1):
            total += (-1) ** i * comb(w_size, i) * comb(n_parties - w_size, j) * value(i + j, i)
    return total


def coefficients(k):
    n = 2 * k

    def pt_hat(w, u):
        """transform of the perfect tensor on u parties at a set of w of them"""
        return sum((-1) ** i * comb(w, i) * comb(u - w, j) * min(i + j, u - i - j)
                   for i in range(w + 1) for j in range(u - w + 1)) * 2 ** (n - u)

    def star_hat(w, holds_h):
        total = 0
        others_in, others_out = w - holds_h, n - 1 - (w - holds_h)
        for hx in (0, 1):
            for i in range(others_in + 1):
                for j in range(others_out + 1):
                    size = i + j + hx
                    value = min(size, n + 2 - size) if not hx else min(n - size, n + 2 - (n - size))
                    total += (-1) ** (i + (hx if holds_h else 0)) * comb(others_in, i) * comb(others_out, j) * value
        return total

    kappa = {}
    for w in range(n, 0, -2):
        for h in (0, 1):
            if h > w or w - h > n - 1:
                continue
            rest = star_hat(w, h)
            for u in range(w + 2, n + 1, 2):
                d = u - w
                for gh in (0, 1):          # does the larger set add the heavy leg
                    if h and gh:
                        continue
                    count = comb(n - 1 - (w - h), d - gh) if d - gh >= 0 else 0
                    if count:
                        rest -= count * kappa[u, h or gh] * pt_hat(w, u)
            kappa[w, h] = Fraction(rest, pt_hat(w, w))
    return kappa


if __name__ == '__main__':
    for k in range(3, 9):
        c = coefficients(k)
        print('2k=%2d' % (2 * k), ' '.join('%d%s:%s' % (w, 'h' if h else ' ', v) for (w, h), v in sorted(c.items(), reverse=True)))
