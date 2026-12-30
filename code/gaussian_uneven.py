"""Unequal parties covering the whole system, none holding more than half: the average entropy of a set of
parties of total size v is S(min(v, V-v)).  Evaluate every listed facet of the five-region cone (complete) on
many random splits, and every listed six-region facet on a few, under all relabellings.

usage: python gaussian_uneven.py n5_facets.json n6_facets.json"""
import itertools
import json
import sys

import numpy as np

from gaussian_haar import S


def table_for(n):
    subsets = [s for r in range(1, n + 1) for s in itertools.combinations(range(n), r)]
    index = {frozenset(s): i for i, s in enumerate(subsets)}
    everything = frozenset(range(n + 1))
    rows = []
    for perm in itertools.permutations(range(n + 1)):
        row = []
        for s in subsets:
            y = frozenset(perm[a] for a in s)
            row.append(index[everything - y if n in y else y])
        rows.append(row)
    return subsets, np.array(rows)


def split(V, parties, rng):
    """random sizes of all parties, each between 1 and V/2"""
    while True:
        kind = rng.integers(3)
        if kind == 2:                                   # two parties close to half, the others small
            a = V // 2 - int(rng.integers(0, 3))
            b = V // 2 - int(rng.integers(0, 3 + V // 10))
            rest = V - a - b
            if rest >= parties - 2:
                cuts = np.sort(rng.choice(np.arange(1, rest), parties - 3, replace=False))
                sizes = [a, b] + np.diff(np.concatenate(([0], cuts, [rest]))).tolist()
                return rng.permutation(sizes).tolist()
        else:
            p = rng.dirichlet(np.ones(parties) * (0.5 if kind else 3.0))
            sizes = np.maximum(1, np.rint(p * V)).astype(int)
            sizes[-1] = V - sizes[:-1].sum()
            if sizes.min() >= 1 and sizes.max() <= V // 2:
                return sizes.tolist()


if __name__ == '__main__':
    V = 120
    table = [float(S(v, V)) for v in range(V // 2 + 1)]
    rng = np.random.default_rng(4)
    for path, n, trials in ((sys.argv[1], 5, 4000), (sys.argv[2], 6, 12)):
        F = np.array(json.load(open(path)), dtype=np.float64)
        subsets, perms = table_for(n)
        assert F.shape[1] == len(subsets)
        worst, where = np.inf, None
        for _ in range(trials):
            sizes = split(V, n + 1, rng)
            vec = np.array([table[min(v, V - v)] for v in (sum(sizes[i] for i in s) for s in subsets)])
            images = vec[perms]
            low = min((F @ images[i:i + 64].T).min() for i in range(0, len(images), 64))
            if low < worst:
                worst, where = low, sizes
        print('%d regions and the rest, V=%d: %d rows, %d splits, all %d relabellings: smallest value %.3e at sizes %s'
              % (n, V, len(F), trials, len(perms), worst, where), flush=True)
