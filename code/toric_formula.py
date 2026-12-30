"""Check the closed form of d_T for the toric inequalities with purifier B_n.

m = 2k+1 regions A, n = 2l+1 regions B, B_n the purifier.  With TA, TB the two parts of T:
  TA empty or not surrounding-free cases:  d_T = -1 if TB is empty and TA surrounds the circle,
  d_T = N(TB) if TA is non-empty, does not surround, and TB is non-empty,  d_T = 0 otherwise,
where N(TB) counts the windows of length l containing TB minus those of length l+1,
both inside the line obtained by cutting the B circle at B_n."""
import itertools

from families import toric, purify, d_of


def surrounds(TA, m):
    k = (m - 1) // 2
    pts = sorted(TA)
    if not pts:
        return False
    gaps = [(pts[(i + 1) % len(pts)] - x - 1) % m for i, x in enumerate(pts)]
    if len(pts) == 1:
        gaps = [m - 1]
    return max(gaps) <= k - 1


def line_count(TB, width, length):
    return sum(all(s <= x < s + width for x in TB) for s in range(length - width + 1))


def closed_form(TA, TB, m, n):
    l = (n - 1) // 2
    if not TB:
        return -1 if surrounds(TA, m) else 0
    if not TA or surrounds(TA, m):
        return 0
    return line_count(TB, l, n - 1) - line_count(TB, l + 1, n - 1)


if __name__ == '__main__':
    for m, n in [(3, 3), (5, 3), (3, 5), (5, 5), (7, 5), (5, 7), (7, 7), (9, 7), (3, 9)]:
        c, parties = toric(m, n)
        q = purify(c, parties, parties - 1)
        rest = parties - 1
        total = 0
        for r in range(1, rest + 1):
            for T in itertools.combinations(range(rest), r):
                TA = [x for x in T if x < m]
                TB = [x - m for x in T if x >= m]
                assert d_of(q, frozenset(T)) == closed_form(TA, TB, m, n), (m, n, T)
                total += 1
        print('toric %d,%d: closed form equals d_T on all %d sets' % (m, n, total), flush=True)
