"""Check (|K|-3)|d_K| <= sum_{i in K} |d_{K-i}| on the listed six-region facets, all seven purifiers.

usage: python coeff_ineq.py n6_facets.json"""
import itertools
import json
import sys

import numpy as np

n = 6
subsets = [frozenset(s) for r in range(1, n + 1) for s in itertools.combinations(range(n), r)]
index = {s: i for i, s in enumerate(subsets)}
V = np.array(json.load(open(sys.argv[1])), dtype=np.int64)
Z = np.array([[t <= x for x in subsets] for t in subsets], dtype=np.int64)
parties = frozenset(range(n + 1))
keep = (V != 0).sum(axis=1) > 3                       # all rows but subadditivity
for p in range(n, -1, -1):
    P = np.zeros((len(subsets), len(subsets)), dtype=np.int64)
    for j, x in enumerate(subsets):
        y = x if p == n or p not in x else frozenset(p if a == n else a for a in parties - x)
        P[index[y], j] = 1
    D = V[keep] @ (Z @ P).T
    worst, tight = -10 ** 9, 0
    for i, K in enumerate(subsets):
        if len(K) >= 4:
            gap = (len(K) - 3) * np.abs(D[:, i]) - np.abs(D[:, [index[K - {a}] for a in K]]).sum(axis=1)
            worst = max(worst, gap.max())
            tight += int(((gap == 0) & (D[:, i] != 0)).sum())
    print('purifier %d: largest excess %d | equalities with d_K != 0: %d' % (p, worst, tight), flush=True)
