"""Cubic-order test of the five-region holographic inequalities.

An inequality is sum_X c_X S_X >= 0 over non-empty sets X of named regions.
For typical free-fermion eigenstates with small regions the first term that
does not cancel is -(1/12V^2) sum_T d_T n_T, where d_T = sum_{X contains T} c_X,
|T| = 3 or 4, and n_T >= 0 counts triples (twice) and additive quadruples whose
entries meet exactly the regions in T.  So d_T <= 0 for all T is sufficient.

Inequalities: Bao et al. 2015 and Hernandez-Cuenca 2019 (arXiv 1903.09148).
Each one is first tested on random weighted graphs, to catch copying errors."""
import itertools
import random

TEXT = [
    ('SA', 'A B', 'AB'),
    ('MMI', 'AB AC BC', 'A B C ABC'),
    ('I3', 'ABC ADE BCDE', 'A BC DE ABCDE'),
    ('I4', 'ABC ABD ACE BDE CDE', 'AB AC BD CE DE ABCDE'),
    ('I5', 'ABC ABD ABE ACD ACE ADE BCE BDE CDE', 'AB AC AD BE CE DE BCD ABCE ABDE ACDE'),
    ('I6', '3ABC 3ABD ABE ACD 3ACE ADE BCD BCE BDE CDE',
     '2AB 2AC AD AE BC 2BD 2CE DE 2ABCD 2ABCE ABDE ACDE'),
    ('I7', '2ABC ABD ABE ACD ADE BCE BDE', 'AB AC AD BC BE DE ABCD ABCE ABDE'),
    ('I8', 'AD BC ABE ACE ADE BDE CDE', 'A B C D AE DE BCE ABDE ACDE'),
]
NAMES = 'ABCDE'


def parse(side, sign, out):
    for tok in side.split():
        k = 0
        while tok[k].isdigit():
            k += 1
        mult = int(tok[:k] or 1)
        X = frozenset(NAMES.index(ch) for ch in tok[k:])
        out[X] = out.get(X, 0) + sign * mult


def vector(lhs, rhs):
    out = {}
    parse(lhs, 1, out)
    parse(rhs, -1, out)
    return {X: c for X, c in out.items() if c}


def graph_entropies(n_parties, n_internal, rng):
    """min cuts of a random graph; terminal n_parties-1 is the purifier"""
    nv = n_parties + n_internal
    edges = [(i, j, rng.choice([0, 0, 1, 2, 5])) for i in range(nv) for j in range(i + 1, nv)]
    memo = {}

    def S(X):
        if X not in memo:
            best = None
            for bits in range(1 << n_internal):
                side = set(X) | {n_parties + t for t in range(n_internal) if bits >> t & 1}
                w = sum(c for i, j, c in edges if (i in side) != (j in side))
                if best is None or w < best:
                    best = w
            memo[X] = best
        return memo[X]
    return S


def images(vec, N=5):
    """all images under permutations of the N+1 parties (the purifier is party N)"""
    seen = {}
    full = frozenset(range(N + 1))
    for perm in itertools.permutations(range(N + 1)):
        w = {}
        for X, c in vec.items():
            Y = frozenset(perm[i] for i in X)
            if N in Y:
                Y = full - Y
            w[Y] = w.get(Y, 0) + c
        key = frozenset((X, c) for X, c in w.items() if c)
        seen[key] = dict(key)
    return list(seen.values())


def dval(vec, T):
    return sum(c for X, c in vec.items() if T <= X)


if __name__ == '__main__':
    rng = random.Random(1)
    vecs = {name: vector(l, r) for name, l, r in TEXT}
    for name, v in vecs.items():
        worst = 10 ** 9
        for trial in range(1500):
            S = graph_entropies(6, 4, rng)
            worst = min(worst, sum(c * S(X) for X, c in v.items()))
        low = {T: dval(v, frozenset(T)) for k in (1, 2) for T in itertools.combinations(range(5), k)}
        print(name, 'smallest value on 1500 random graphs', worst,
              '| pair and single sums all zero', all(x == 0 for x in low.values()))
    print()
    for name, v in vecs.items():
        if name == 'SA':
            continue
        orbit = images(v)
        bad, worst_d = 0, None
        for w in orbit:
            pos = []
            for k in (3, 4):
                for T in itertools.combinations(range(5), k):
                    d = dval(w, frozenset(T))
                    if d > 0:
                        pos.append((''.join(NAMES[i] for i in T), d))
            if pos:
                bad += 1
                if worst_d is None or len(pos) < len(worst_d[0]):
                    worst_d = (pos, w)
        print(name, 'images', len(orbit), '| images with some d_T > 0:', bad)
        if worst_d:
            pos, w = worst_d
            terms = sorted(w.items(), key=lambda kv: (-kv[1], len(kv[0]), sorted(kv[0])))
            print('   example:', ' '.join('%+d %s' % (c, ''.join(NAMES[i] for i in sorted(X))) for X, c in terms))
            print('   positive d_T:', pos)
            print('   all nonzero d_T:', [(''.join(NAMES[i] for i in T), dval(w, frozenset(T)))
                                          for k in (3, 4) for T in itertools.combinations(range(5), k)
                                          if dval(w, frozenset(T))])
