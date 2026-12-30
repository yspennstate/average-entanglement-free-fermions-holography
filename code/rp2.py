"""The projective plane inequalities, eq. (2.4) of arXiv 2401.13029, for m regions A and m regions B.

1/2 sum_{j=1}^{m-1} sum_i [S(A_i^(j) B_{i+j}^(m-j)) + S(A_i^(j) B_{i+j+1}^(m-j))] ... >= sum_{i,j} S(A_i^(j-1) B_{i+j}^(m-j))
+ (m-1) S(A).  The index offsets are read from a text extraction, so each candidate reading is tested:
superbalance, no positive d_T, and validity on random graphs."""
import itertools
import random
from collections import defaultdict
from fractions import Fraction

from families import purify, d_of


def win(start, length, m, offset=0):
    return [offset + (start + i) % m for i in range(length)]


def rp2(m, a, b, r):
    """offsets of the B window: a, b for the two left-hand terms and r for the right-hand one"""
    c = defaultdict(Fraction)
    for j in range(1, m):
        for i in range(m):
            for off in (a, b):
                c[frozenset(win(i, j, m) + win(i + j + off, m - j, m, m))] += Fraction(1, 2)
    c[frozenset(range(m))] += m - 1
    for i in range(m):
        for j in range(1, m + 1):
            c[frozenset(win(i, j - 1, m) + win(i + j + r, m - j, m, m))] -= 1
    c.pop(frozenset(), None)
    return {X: v for X, v in c.items() if v}


def check(q, rest):
    for size in (1, 2):
        for T in itertools.combinations(range(rest), size):
            if d_of(q, frozenset(T)) != 0:
                return False
    return all(d_of(q, frozenset(T)) <= 0 for size in range(3, rest + 1) for T in itertools.combinations(range(rest), size))


def mincut(n_terms, inner, edges, X):
    """smallest cut with the terminals in X on one side and the other terminals on the other"""
    best = None
    for bits in itertools.product((0, 1), repeat=inner):
        side = [1 if t in X else 0 for t in range(n_terms)] + list(bits)
        v = sum(w for a, b, w in edges if side[a] != side[b])
        best = v if best is None or v < best else best
    return best


def valid_on_graphs(c, parties, trials=300, inner=4, seed=1):
    rng = random.Random(seed)
    for _ in range(trials):
        nodes = parties + inner
        edges = [(a, b, rng.randint(1, 6)) for a in range(nodes) for b in range(a + 1, nodes) if rng.random() < 0.3]
        cache = {}
        total = 0
        for X, v in c.items():
            if X not in cache:
                cache[X] = mincut(parties, inner, edges, X)
            total += v * cache[X]
        if total < 0:
            return False
    return True


def triple_failures(q, rest):
    neg = bad = 0
    for size in range(3, rest + 1):
        for T in itertools.combinations(range(rest), size):
            if d_of(q, frozenset(T)) < 0:
                neg += 1
                bad += not any(d_of(q, frozenset(S)) < 0 for S in itertools.combinations(T, 3))
    return neg, bad


if __name__ == '__main__':
    good = []
    for a, b, r in itertools.product((-1, 0, 1), repeat=3):
        if a > b:
            continue
        ok = True
        for m in (3, 4):
            q = purify(rp2(m, a, b, r), 2 * m, 2 * m - 1)
            ok = ok and len(q) > 0 and check(q, 2 * m - 1)
        if ok and all(valid_on_graphs(rp2(m, a, b, r), 2 * m) for m in (3, 4)):
            good.append((a, b, r))
    print('readings that pass the three tests:', good, flush=True)
    for a, b, r in good[:2]:
        for m in (2, 3, 4, 5, 6, 7):
            q = purify(rp2(m, a, b, r), 2 * m, 2 * m - 1)
            neg, bad = triple_failures(q, 2 * m - 1)
            print('offsets', (a, b, r), 'm', m, 'superbalanced and nonpositive', check(q, 2 * m - 1),
                  '| sets with d_T<0', neg, '| without negative triple', bad, flush=True)
