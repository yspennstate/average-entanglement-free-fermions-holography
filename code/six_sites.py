"""The triple property for the listed five- and six-region facets.

Input: data/n=5/facets.json or data/n=6/facets.json of github.com/SergioHC95/Holographic-Entropy-Cone
(commit 695490ac77): one row per orbit, subsets of ABCDEF ordered by size, then lexicographically.
usage: python six.py facets.json number_of_regions

For each row and each of the n+1 choices of purifier: is it superbalanced, is d_T <= 0, and does every
set T with d_T < 0 contain a three-element set T' with d_T' < 0?"""
import hashlib
import itertools
import json
import sys

import numpy as np


def run(path, n):
    raw = open(path, 'rb').read()
    print('sha256', hashlib.sha256(raw).hexdigest()[:16])
    subsets = [frozenset(s) for r in range(1, n + 1) for s in itertools.combinations(range(n), r)]
    index = {s: i for i, s in enumerate(subsets)}
    V = np.array(json.loads(raw), dtype=np.int64)
    assert V.shape[1] == len(subsets)
    Z = np.array([[t <= x for x in subsets] for t in subsets], dtype=np.int64)
    low = [i for i, s in enumerate(subsets) if len(s) <= 2]
    high = [i for i, s in enumerate(subsets) if len(s) >= 3]
    inside = [(t, [index[frozenset(c)] for c in itertools.combinations(sorted(subsets[t]), 3)]) for t in high]
    parties = frozenset(range(n + 1))
    print('rows', len(V), '| distinct', len({r.tobytes() for r in V}))
    # party n is the purifier of the file; to make party p the purifier, a set containing p is
    # replaced by its complement and party n takes the label p
    for p in range(n, -1, -1):
        P = np.zeros((len(subsets), len(subsets)), dtype=np.int64)
        for j, x in enumerate(subsets):
            y = x if p == n or p not in x else frozenset(p if a == n else a for a in parties - x)
            P[index[y], j] = 1
        D = V @ (Z @ P).T
        balanced = (D[:, low] == 0).all(axis=1)
        neg = D < 0
        bad = np.zeros(len(V), dtype=bool)
        for t, triples in inside:
            bad |= neg[:, t] & ~neg[:, triples].any(axis=1)
        pos = (D[:, high] > 0).any(axis=1)
        other = np.flatnonzero(~balanced)
        print('purifier %d: superbalanced %d | of these with a positive d_T %d | with a negative set holding '
              'no negative triple %d | nonzero entries of the others %s'
              % (p, balanced.sum(), (balanced & pos).sum(), (balanced & bad).sum(),
                 [int((V[i] != 0).sum()) for i in other]), flush=True)


if __name__ == '__main__':
    run(sys.argv[1], int(sys.argv[2]))
