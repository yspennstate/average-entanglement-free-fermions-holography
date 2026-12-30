"""Two facts used for regions of arbitrary sizes.

1. For every balanced superbalanced facet of the five-region cone and every set T of at least
   three regions with d_T < 0, some three-element subset T' of T has d_T' < 0.
2. In a random closed walk on the blocks of an even partition, three edges never disconnect the
   graph unless two of them already do (every cut of a closed walk is even)."""
import itertools
import random

from hei_cubic import TEXT, vector, images, dval


def facets():
    bad = total = 0
    for name, l, r in TEXT[1:]:
        for w in images(vector(l, r)):
            total += 1
            d = {frozenset(T): dval(w, frozenset(T)) for k in (3, 4, 5) for T in itertools.combinations(range(5), k)}
            assert max(d.values()) <= 0 and min(d.values()) < 0
            for T, v in d.items():
                if v < 0 and not any(d[frozenset(S)] < 0 for S in itertools.combinations(sorted(T), 3)):
                    bad += 1
    print('balanced facets', total, '| sets without a negative triple inside', bad)


def connected(n, edges):
    seen, stack = {0}, [0]
    while stack:
        v = stack.pop()
        for a, b in edges:
            for x, y in ((a, b), (b, a)):
                if x == v and y not in seen:
                    seen.add(y)
                    stack.append(y)
    return len(seen) == n


def cuts(trials=20000):
    rng = random.Random(7)
    checked = 0
    for _ in range(trials):
        m = 2 * rng.randint(2, 6)
        pos = list(range(m))
        rng.shuffle(pos)
        block, i, k = [0] * m, 0, 0
        while i < m:
            size = 2 * rng.randint(1, (m - i) // 2)
            for p in pos[i:i + size]:
                block[p] = k
            i, k = i + size, k + 1
        edges = [(block[i], block[i - 1]) for i in range(m)]
        for S in itertools.combinations(range(m), 3):
            pairs_ok = all(connected(k, [e for j, e in enumerate(edges) if j not in P])
                           for P in itertools.combinations(S, 2))
            if pairs_ok:
                checked += 1
                assert connected(k, [e for j, e in enumerate(edges) if j not in S]), (edges, S)
    print('edge triples with no separating pair checked', checked, '| all leave the graph connected')


if __name__ == '__main__':
    facets()
    cuts(3000)
