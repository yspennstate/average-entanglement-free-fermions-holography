"""The triple property for the cyclic and toric families of holographic entropy inequalities.

An inequality is a dictionary {frozenset of parties: coefficient}, meaning sum c_X S_X >= 0.
d_T = sum of c_X over X containing T, computed after removing one party as purifier."""
import itertools
from collections import defaultdict


def window(start, length, n, offset=0):
    return [offset + (start + i) % n for i in range(length)]


def toric(m, n):
    """Czech et al: sum_ij S(A_i^+ B_j^-) >= sum_ij S(A_i^- B_j^-) + S(A_1..A_m), m, n odd"""
    k, l = (m - 1) // 2, (n - 1) // 2
    c = defaultdict(int)
    for i in range(m):
        for j in range(n):
            c[frozenset(window(i, k + 1, m) + window(j, l, n, m))] += 1
            c[frozenset(window(i, k, m) + window(j, l, n, m))] -= 1
    c[frozenset(range(m))] -= 1
    c.pop(frozenset(), None)
    return c, m + n


def purify(c, parties, p):
    out = defaultdict(int)
    for X, v in c.items():
        Y = frozenset(range(parties)) - X if p in X else X
        if Y:
            out[Y] += v
    return out


def d_of(c, T):
    return sum(v for X, v in c.items() if T <= X)


def report(name, c, parties, purifier):
    q = purify(c, parties, purifier)
    rest = [x for x in range(parties) if x != purifier]
    low = {frozenset(T): d_of(q, frozenset(T)) for r in (1, 2, 3) for T in itertools.combinations(rest, r)}
    balanced = all(low[frozenset(T)] == 0 for r in (1, 2) for T in itertools.combinations(rest, r))
    neg = bad = pos = 0
    for r in range(3, len(rest) + 1):
        for T in itertools.combinations(rest, r):
            v = d_of(q, frozenset(T))
            pos += v > 0
            if v < 0:
                neg += 1
                bad += not any(low[frozenset(S)] < 0 for S in itertools.combinations(T, 3))
    print('%-14s purifier %2d  superbalanced %s  sets with d_T<0: %5d  positive: %d  without negative triple: %d'
          % (name, purifier, balanced, neg, pos, bad), flush=True)
    return balanced, neg, pos, bad


if __name__ == '__main__':
    for n in (5, 7, 9, 11, 13):
        c, parties = toric(n, 1)          # m = n, one B which is the purifier: the cyclic family
        report('cyclic %d' % n, c, parties, parties - 1)
    for m, n in [(3, 3), (5, 3), (3, 5), (5, 5), (7, 3), (7, 5), (7, 7)]:
        c, parties = toric(m, n)
        report('toric %d,%d' % (m, n), c, parties, parties - 1)
        report('toric %d,%d' % (m, n), c, parties, 0)
