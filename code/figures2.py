"""The figures of the second paper, and the numerical checks behind them.

usage: figures2.py [name ...]   (all figures if none is given)"""
import itertools
import os
import sys
from math import comb, log

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from energy_check import group, energy, averages
from coset_mmi import table
from hei_cubic import TEXT, vector, images, dval

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fig')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, GREEN, RED, GREY = '#1f5fa8', '#d9822b', '#2e8b57', '#b33a3a', '#999999'
rng = np.random.default_rng(11)
L2 = log(2)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    plt.close(fig)
    print('figure', name, flush=True)


def ent(lam):
    lam = np.clip(lam, 1e-300, 1)
    r = np.clip(1 - lam, 1e-300, 1)
    return -(lam * np.log(lam) + r * np.log(r))


def torus_c(dims, idx, n=None):
    """correlation matrix on the sites idx of a torus for one random eigenstate"""
    V = int(np.prod(dims))
    if n is None:
        n = rng.integers(0, 2, V)
    g = np.fft.ifftn(n.reshape(dims))
    co = np.array(np.unravel_index(idx, dims)).T
    d = (co[:, None, :] - co[None, :, :]) % np.array(dims)
    return g[tuple(np.moveaxis(d, 2, 0))]


def sample_S(dims, idx, shots):
    return np.array([ent(np.linalg.eigvalsh(torus_c(dims, idx))).sum() for _ in range(shots)])


def H3(dims_V, size, E):
    V = dims_V
    return size * L2 - size ** 2 / (2 * V) - (2 * size ** 3 + E) / (12 * V ** 2)


def cyc_energy(V, A):
    ind = np.zeros(V)
    ind[list(A)] = 1
    conv = np.rint(np.real(np.fft.ifft(np.fft.fft(ind) ** 2)))
    return float((conv ** 2).sum())


def box(ax, x, y, text, color='k', fc='white'):
    ax.text(x, y, text, ha='center', va='center', color=color,
            bbox=dict(boxstyle='round', fc=fc, ec=color))


def fig_regions():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    cols = [BLUE, ORANGE, GREEN]
    N = 12
    for ax in axs:
        ax.set_xlim(-0.5, N - 0.5)
        ax.set_ylim(-0.5, N - 0.5)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
    x, y = np.meshgrid(range(N), range(N))
    for ax in axs:
        ax.scatter(x, y, s=6, color='#dddddd')
    for k, (cx, cy) in enumerate([(2, 8), (8, 9), (6, 2)]):
        pts = [(cx + i, cy + j) for i in range(2) for j in range(2)]
        axs[0].scatter(*zip(*pts), s=14, color=cols[k])
    for k, (px, py) in enumerate([(0, 0), (1, 0), (0, 1)]):
        axs[1].scatter(x[(x % 2 == px) & (y % 2 == py)], y[(x % 2 == px) & (y % 2 == py)], s=14, color=cols[k])
    lab = rng.integers(0, 4, x.shape)
    for k in range(3):
        axs[2].scatter(x[lab == k], y[lab == k], s=14, color=cols[k])
    for ax, t in zip(axs, ['small, any shape', 'three sublattices', 'random']):
        ax.set_title(t)
    save(fig, 'regions')


def fig_map():
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 4)
    for y, label in enumerate(['interlaced cosets', 'arbitrary shapes', 'random sites', 'random Gaussian state']):
        ax.text(-0.02, y + 0.5, label, ha='right', va='center')
    ax.barh(3.5, 1.0, 0.8, color=GREEN, alpha=0.75)
    ax.text(0.5, 3.5, 'all inequalities (every division, every size)', ha='center', va='center')
    ax.barh(2.5, 1.0, 0.8, color=GREEN, alpha=0.55)
    ax.text(0.5, 2.5, 'all inequalities (every filling, large size)', ha='center', va='center')
    ax.barh(1.5, 0.06, 0.8, color=GREEN, alpha=0.75)
    ax.barh(1.5, 1 / 3 - 0.06, 0.8, left=0.06, color=BLUE, alpha=0.45)
    ax.barh(1.5, 2 / 3, 0.8, left=1 / 3, color=GREY, alpha=0.3)
    ax.text(0.2, 1.5, 'third order: all', ha='center', va='center')
    ax.text(2 / 3, 1.5, 'open', ha='center', va='center')
    ax.annotate('all, below $c/(N+\\ln V)$', xy=(0.03, 1.12), xytext=(0.2, 0.98), fontsize=8, va='center',
                arrowprops={'arrowstyle': '->', 'lw': 0.7})
    ax.barh(0.4, 1.0, 0.7, color=GREY, alpha=0.2)
    for x, t in [(0.5, 'classes mod 6'), (0.75, 'three sublattices')]:
        ax.plot(x, 0.5, 'X', color=RED, ms=9)
        ax.text(x, 0.2, t, ha='center', va='center', fontsize=8)
    ax.text(0.2, 0.4, 'monogamy fails at X', ha='center', va='center')
    ax.set_yticks([])
    ax.set_xlabel('total filling of the regions (averages)')
    ax.spines['left'].set_visible(False)
    save(fig, 'map')


def fig_energy():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={'width_ratios': [1.2, 1]})
    A = [1, 3, 4, 7, 9, 12, 13]
    a.scatter(range(15), [0] * 15, s=12, color='#dddddd')
    a.scatter(A, [0] * len(A), s=40, color=BLUE)
    for (p, q), c in [((1, 9), ORANGE), ((3, 7), GREEN)]:
        mid, r = (p + q) / 2, (q - p) / 2
        t = np.linspace(0, np.pi, 80)
        a.plot(mid + r * np.cos(t), r * np.sin(t) * 0.35, color=c)
    a.set_title('1 + 9 = 3 + 7')
    a.set_ylim(-0.6, 1.8)
    a.axis('off')
    V, m = 1024, 32
    sets = {'coset': range(0, V, V // m), 'interval': range(m),
            '2d\nprogression': [i + 100 * j for i in range(8) for j in range(4)],
            'random': rng.choice(V, m, replace=False)}
    sidon = [(2 * 31 * k + (k * k) % 31) for k in range(31)]
    sets['Sidon'] = sidon
    vals = [cyc_energy(4096 if k == 'Sidon' else V, v) / len(list(v)) ** 3 for k, v in sets.items()]
    b.bar(range(len(vals)), vals, color=[RED, ORANGE, GREEN, BLUE, GREY])
    b.set_xticks(range(len(vals)), list(sets), fontsize=7)
    b.set_ylabel('$e(A)=E(A)/|A|^3$')
    save(fig, 'energy')


def fig_partitions():
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.0))
    pos = [(0, 1), (1, 1), (1, 0), (0, 0)]
    cases = [([(0, 1), (2, 3)], '$x_1=x_3$\n$|A|^3$'), ([(0, 3), (1, 2)], '$x_2=x_4$\n$|A|^3$'),
             ([(0, 2), (1, 3)], '$x_1+x_3=x_2+x_4$\n$E(A)$'), ([(0, 1, 2, 3)], 'no equation\n$|A|^4$, weight $-2$')]
    for ax, (blocks, text) in zip(axs, cases):
        for b, c in zip(blocks, [BLUE, ORANGE]):
            pts = [pos[i] for i in b] + ([pos[b[0]]] if len(b) > 2 else [])
            ax.plot(*zip(*pts), color=c, lw=2.5)
        for i, (x, y) in enumerate(pos):
            ax.scatter(x, y, s=130, color='white', edgecolor='k', zorder=3)
            ax.text(x, y, str(i + 1), ha='center', va='center', zorder=4)
        ax.set_title(text, fontsize=8)
        ax.set_xlim(-0.3, 1.3)
        ax.set_ylim(-0.3, 1.3)
        ax.axis('off')
    save(fig, 'partitions')


def fig_binary():
    u = np.linspace(0, 1, 300)
    Hu = ent((1 + np.sqrt(u)) / 2)
    up = L2 - u / 2 - u ** 2 / 12
    low = up - (L2 - 7 / 12) * u ** 3
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.4))
    a.plot(u, Hu, color='k', label='$H(u)$')
    a.plot(u, up, '--', color=BLUE, label='upper polynomial')
    a.plot(u, low, ':', color=ORANGE, label='lower polynomial')
    a.set_xlabel('$u=(2c-1)^2$')
    a.legend(fontsize=7)
    b.plot(u, up - Hu, color=BLUE, label='upper $-H$')
    b.plot(u, Hu - low, color=ORANGE, label='$H-$lower')
    b.set_xlabel('$u$')
    b.set_yscale('symlog', linthresh=1e-4)
    b.legend(fontsize=7)
    save(fig, 'binary')


def fig_boxes():
    N = 24
    V = N * N
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.5), gridspec_kw={'width_ratios': [1, 1.6]})
    a.add_patch(plt.Rectangle((0, 12), 12, 12, color=BLUE, alpha=0.6))
    a.add_patch(plt.Rectangle((0, 2), 24, 6, color=ORANGE, alpha=0.6))
    a.text(6, 18, 'square', ha='center', va='center')
    a.text(12, 5, 'strip', ha='center', va='center')
    a.set_xlim(0, 24)
    a.set_ylim(0, 24)
    a.set_aspect('equal')
    a.set_xticks([])
    a.set_yticks([])
    fill, diff, err, pred = [], [], [], []
    for side in (4, 6, 8, 10, 12):
        m = side * side
        square = np.array([i * N + j for i in range(side) for j in range(side)])
        strip = np.arange(m)

        def energy2(idx):
            ind = np.zeros(V)
            ind[idx] = 1
            conv = np.real(np.fft.ifft2(np.fft.fft2(ind.reshape(N, N)) ** 2))
            return float((np.rint(conv) ** 2).sum())
        d = []
        for _ in range(250):
            n = rng.integers(0, 2, V)
            d.append((ent(np.linalg.eigvalsh(torus_c((N, N), square, n))).sum()
                      - ent(np.linalg.eigvalsh(torus_c((N, N), strip, n))).sum()) / m)
        fill.append(m / V)
        diff.append(np.mean(d))
        err.append(np.std(d) / np.sqrt(len(d)))
        pred.append((energy2(strip) - energy2(square)) / (12 * V ** 2 * m))
    print('  boxes', ' '.join('%.3f:%.5f(%.5f)/%.5f' % t for t in zip(fill, diff, err, pred)))
    b.errorbar(fill, diff, err, marker='o', ms=3, color=BLUE, label='sampled')
    b.plot(fill, pred, '--', color=GREY, label='$(E_{strip}-E_{square})/12V^2|A|$')
    b.axhline(0, color='k', lw=0.6)
    b.set_xlabel('filling')
    b.set_ylabel('$(S_{square}-S_{strip})/|A|$')
    b.legend(fontsize=7)
    save(fig, 'boxes')


def fig_scatter():
    from slope_limit import averages as ring
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for V, color in [(16, RED), (64, ORANGE), (256, BLUE)]:
        S, E = ring(V, 200000)
        ax.plot(E, (S - S[0]) * V * V, 'o-', ms=4, color=color, label='$V=%d$' % V)
    E = np.array([28, 64])
    ax.plot(E, -(E - 28) / 12, '--', color='k', label='slope $-1/12$')
    ax.set_xticks([28, 44, 64], ['28\nSidon set', '44\ninterval', '64\nsubgroup'])
    ax.set_xlabel('$E(A)$, $|A|=4$')
    ax.set_ylabel('$V^2\\,(\\langle S_A\\rangle-\\langle S_{Sidon}\\rangle)$')
    ax.legend(fontsize=7)
    save(fig, 'scatter')


def coset_value(q):
    return sum(comb(q, k) * ent(k / q) for k in range(q + 1)) / 2 ** q


def fig_curves():
    marks = iter('os^D')
    V = 512
    fr = [1 / 16, 1 / 8, 1 / 4, 3 / 8, 1 / 2]
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    f = np.linspace(0.001, 0.5, 100)
    for name, color, e in [('random set', GREEN, None), ('interval', BLUE, 2 / 3), ('sublattice', RED, 1.0)]:
        if name == 'sublattice':
            xs = [1 / q for q in (16, 8, 4, 2)]
            ys = [coset_value(q) for q in (16, 8, 4, 2)]
        else:
            xs, ys = [], []
            for x in fr:
                m = int(x * V)
                idx = np.arange(m) if name == 'interval' else rng.choice(V, m, replace=False)
                ys.append(sample_S((V,), idx, 60).mean() / m)
                xs.append(x)
        ax.plot(xs, ys, next(marks), ms=4, color=color, label=name)
        ev = f if e is None else e
        ax.plot(f, L2 - f / 2 - (2 + ev) * f ** 2 / 12, '--', color=color, lw=1)
    ax.set_xlabel('filling $f$')
    ax.set_ylabel('$\\langle S_A\\rangle/|A|$')
    ax.legend()
    save(fig, 'curves')


def remainder(dims, idx, shots):
    out = []
    for _ in range(shots):
        lam = np.clip(np.linalg.eigvalsh(torus_c(dims, idx)), 0, 1)
        u = (2 * lam - 1) ** 2
        out.append((L2 - u / 2 - u ** 2 / 12 - ent(lam)).sum())
    return np.mean(out)


def fig_error():
    V = 512
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    f = np.array([1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2])
    for name, color in [('interval', BLUE), ('random', GREEN)]:
        ys = []
        for x in f:
            m = int(x * V)
            idx = np.arange(m) if name == 'interval' else rng.choice(V, m, replace=False)
            ys.append(remainder((V,), idx, 60) / V)
        ax.loglog(f, ys, 'o-', ms=3, color=color, label=name)
    ax.loglog(f, [(L2 - 7 / 12) * (15 * x ** 4 + 30 * x ** 5 + 16 * x ** 6) for x in f], 'k--', label='bound')
    ax.set_xlabel('$f$')
    ax.set_ylabel('$(U_A-\\langle S_A\\rangle)/V$')
    ax.set_xticks(f, ['1/32', '1/16', '1/8', '1/4', '1/2'])
    ax.minorticks_off()
    ax.legend()
    save(fig, 'error')


def fig_concentration():
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for V, color in [(64, GREY), (256, ORANGE), (512, BLUE)]:
        m = V // 8
        idx = [np.arange(k * m, (k + 1) * m) for k in range(3)]
        vals = []
        for _ in range(200 if V < 512 else 80):
            n = rng.integers(0, 2, V)

            def S(*ks):
                return ent(np.linalg.eigvalsh(torus_c((V,), np.concatenate([idx[k] for k in ks]), n))).sum()
            vals.append((S(0, 1) + S(0, 2) + S(1, 2) - S(0) - S(1) - S(2) - S(0, 1, 2)) / V)
        ax.hist(vals, bins=25, density=True, alpha=0.6, color=color, label='$V=%d$' % V)
        print('  concentration V', V, 'mean %.5f sd %.5f' % (np.mean(vals), np.std(vals)))
    ax.set_xlabel('$-I_3/V$, three intervals of $V/8$ sites')
    ax.legend()
    save(fig, 'concentration')


def node(ax, x, y, t, c):
    ax.scatter(x, y, s=260, color=c, zorder=3)
    ax.text(x, y, t, ha='center', va='center', color='white', zorder=4)


def fig_star():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6))
    P = {'i': (-1, 0.8), 'j': (0, 1.2), 'k': (1, 0.8)}
    for name, (x, y) in P.items():
        a.plot([0, x], [0, y], color=BLUE)
        a.text(x / 2 + (-0.17 if x > 0 else 0.06), y / 2 + 0.07, '$w$', color=BLUE)
        node(a, x, y, name, BLUE)
    a.plot([0, 0], [0, -1], color=ORANGE, lw=3)
    a.text(0.08, -0.55, '$2w$', color=ORANGE)
    node(a, 0, -1, 'O', ORANGE)
    node(a, 0, 0, '', 'k')
    a.set_title('star for one set $T$, $|T|=3$')
    P = {'A': (-1.2, 1), 'B': (0, 1.3), 'C': (1.2, 1)}
    O = (0, -1.3)
    centres = {('A', 'B'): (-0.75, 0.25), ('B', 'C'): (0.75, 0.25), ('A', 'C'): (0, 0.55), ('A', 'B', 'C'): (0, -0.3)}
    for T, (x, y) in centres.items():
        for t in T:
            b.plot([x, P[t][0]], [y, P[t][1]], color=BLUE, lw=0.8)
        b.plot([x, O[0]], [y, O[1]], color=ORANGE, lw=0.8)
        b.scatter(x, y, s=25, color='k', zorder=3)
    for t, (x, y) in P.items():
        b.plot([x, O[0]], [y, O[1]], color=GREY, lw=1.2, ls='--')
        node(b, x, y, t, BLUE)
    node(b, *O, 'O', ORANGE)
    b.set_title('the whole graph for three regions')
    for ax in (a, b):
        ax.axis('off')
    save(fig, 'star')


def graph_vector(dims, els, regs):
    """weights of the stars and direct edges, and the vector H, for given regions"""
    V, N = len(els), len(regs)

    def U(X):
        return sorted(sum((regs[i] for i in X), []))
    subsets = [X for k in range(1, N + 1) for X in itertools.combinations(range(N), k)]
    sq = {X: len(U(X)) for X in subsets}
    H = {X: H3(V, sq[X], energy(dims, els, U(X))) for X in subsets}
    part = {}
    for T in subsets:
        part[T] = H[T] - sum(part[R] for k in range(1, len(T)) for R in itertools.combinations(T, k))
    w = {T: -part[T] for T in subsets if len(T) > 1}
    lam = {i: H[(i,)] - sum(w[T] for T in w if i in T) for i in range(N)}
    return subsets, H, w, lam


def min_cut(X, w, lam):
    stars = list(w)
    best = None
    for bits in itertools.product((0, 1), repeat=len(stars)):
        c = sum(lam[i] for i in X)
        for side, T in zip(bits, stars):
            inside = sum(1 for i in T if i in X)
            if side:      # centre on the side of X
                c += w[T] * (len(T) - inside) + w[T] * (len(T) - 1)
            else:
                c += w[T] * inside
        if best is None or c < best:
            best = c
    return best


def fig_graphcheck():
    xs, ys, low = [], [], 9.0
    for dims in [(12,), (3, 4), (2, 2, 2, 2), (5, 5)]:
        els, F = group(dims)
        V = len(els)
        for N in (3, 4):
            m = V // 3
            for _ in range(6):
                perm = rng.permutation(V)[:m].tolist()
                regs = [perm[i::N] for i in range(N)]
                subsets, H, w, lam = graph_vector(dims, els, regs)
                low = min(low, min(w.values()), min(lam.values()))
                for X in subsets:
                    xs.append(H[X])
                    ys.append(min_cut(X, w, lam))
    print('  graphcheck: points', len(xs), 'largest |cut - H|', max(abs(a - b) for a, b in zip(xs, ys)),
          'smallest weight', low)
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, max(xs)], [0, max(xs)], color=GREY, lw=0.8)
    ax.plot(xs, ys, '.', ms=3, color=BLUE)
    ax.set_xlabel('$H_X$')
    ax.set_ylabel('minimal cut')
    save(fig, 'graphcheck')


def I3_from(S, A, B, C):
    f = lambda *Z: S(sorted(sum(Z, [])))
    return f(A, B) + f(A, C) + f(B, C) - f(A) - f(B) - f(C) - f(A, B, C)


def mixed(dims, els, A, B, C):
    E = lambda Z: energy(dims, els, Z) if Z else 0
    return E(A + B + C) - E(A + B) - E(A + C) - E(B + C) + E(A) + E(B) + E(C)


def fig_mmi():
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    for dims, color in [((12,), ORANGE), ((2, 2, 2, 2), GREEN), ((18,), BLUE), ((20,), RED)]:
        els, F = group(dims)
        V = len(els)
        xs, ys = [], []
        for _ in range(8):
            p = rng.permutation(V)[:3].tolist()
            A, B, C = [p[0]], [p[1]], [p[2]]
            S = lambda Z: averages(F, Z, V)[2]
            ys.append(I3_from(S, A, B, C))
            xs.append((12 + mixed(dims, els, A, B, C)) / (12 * V ** 2))
        ax.plot(xs, ys, 'o', ms=4, color=color, label='$V=%d$' % V)
        print('  mmi V', V, 'ratios', ' '.join('%.2f' % (y / x) for x, y in zip(xs, ys)))
    m = ax.get_xlim()[1]
    ax.plot([0, m], [0, m], color=GREY, lw=0.8)
    ax.set_xlabel('$(12abc+q_{ABC})/12V^2$')
    ax.set_ylabel('exact $-I_3$, single sites')
    ax.legend(fontsize=7)
    save(fig, 'mmi')


NAMES5 = ['I2', 'I3', 'I4', 'I5', 'I6', 'I7', 'I8']


def fig_dT():
    Ts = [frozenset(T) for k in (3, 4) for T in itertools.combinations(range(5), k)]
    rows, ticks = [], []
    count = 0
    for k, (name, l, r) in enumerate(TEXT[1:]):
        orb = images(vector(l, r))
        count += len(orb)
        M = np.array([[dval(w, T) for T in Ts] for w in orb])
        for w in orb:
            assert all(dval(w, frozenset((i,))) == 0 for i in range(5))
            assert all(dval(w, frozenset(T)) == 0 for T in itertools.combinations(range(5), 2))
        rows.append([M[:, j].min() for j in range(len(Ts))])
        rows.append([M[:, j].mean() for j in range(len(Ts))])
        ticks += ['family %d, least' % (k + 2), 'family %d, mean' % (k + 2)]
        assert M.max() <= 0
    print('  dT: balanced and superbalanced members', count)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    im = ax.imshow(np.array(rows), aspect='auto', cmap='Blues_r', vmax=0)
    ax.set_yticks(range(len(ticks)), ticks, fontsize=7)
    ax.set_xticks(range(len(Ts)), [''.join('ABCDE'[i] for i in sorted(T)) for T in Ts], rotation=90, fontsize=7)
    fig.colorbar(im, ax=ax, label='$d_T$')
    save(fig, 'dT')


def fig_facets():
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for dims, color in [((2, 2, 2, 2), GREEN), ((18,), BLUE)]:
        els, F = group(dims)
        V = len(els)
        pts = [0, 1, 2, 4, 8] if len(dims) > 1 else [0, 1, 3, 7, 12]
        S, H = {}, {}
        for k in range(1, 6):
            for X in itertools.combinations(range(5), k):
                A = sorted(pts[i] for i in X)
                S[frozenset(X)] = averages(F, A, V)[2]
                H[frozenset(X)] = H3(V, k, energy(dims, els, A))
        ratios = []
        for name, l, r in TEXT[1:]:
            for w in images(vector(l, r)):
                den = sum(c * H[X] for X, c in w.items())
                ratios.append(sum(c * S[X] for X, c in w.items()) / den)
        print('  facets V', V, 'count', len(ratios), 'ratio range %.3f %.3f' % (min(ratios), max(ratios)))
        ax.plot(sorted(ratios), '.', ms=3, color=color, label='$V=%d$' % V)
    ax.axhline(0, color=RED, lw=0.8)
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlabel('facet, sorted')
    ax.set_ylabel('value on exact / value on $H$')
    ax.legend()
    save(fig, 'facets')


def fig_sublattice():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.6), gridspec_kw={'width_ratios': [1, 1.7]})
    x, y = np.meshgrid(range(8), range(8))
    for (px, py), c, t in [((0, 0), BLUE, 'A'), ((1, 0), ORANGE, 'B'), ((0, 1), GREEN, 'C'), ((1, 1), '#dddddd', 'purifier')]:
        sel = (x % 2 == px) & (y % 2 == py)
        a.scatter(x[sel], y[sel], s=30, color=c, label=t)
    a.set_aspect('equal')
    a.axis('off')
    a.legend(loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=6, frameon=False)
    els, F = group((2, 2))
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
    C = np.einsum('sk,ka,kb->sab', bits, F.conj(), F)
    vals = np.zeros(16)
    for s in range(16):
        S = lambda Z, s=s: ent(np.linalg.eigvalsh(C[s][np.ix_(Z, Z)])).sum()
        vals[s] = I3_from(S, [0], [1], [2])
    exact = 1.5 * L2 - 2 * ent(0.25)
    print('  sublattice: mean', vals.mean(), 'formula', exact)
    for K, color in [(16, GREY), (64, ORANGE), (256, BLUE)]:
        m = vals[rng.integers(0, 16, (4000, K))].mean(axis=1)
        b.hist(m, bins=40, density=True, alpha=0.6, color=color, label='$|K|=%d$' % K)
    b.axvline(exact, color='k', lw=1)
    b.axvline(0, color=RED, lw=1)
    b.set_xlabel('$-I_3/|K|$')
    b.legend(fontsize=7)
    save(fig, 'sublattice')


def fig_threshold():
    qs = list(range(3, 15))
    ys = []
    for q in qs:
        els, F = group((q,))
        bits = ((np.arange(1 << q)[:, None] >> np.arange(q)) & 1).astype(float)
        C = np.einsum('sk,ka,kb->sab', bits, F.conj(), F, optimize=True)

        def S(Z):
            return ent(np.linalg.eigvalsh(C[:, Z][:, :, Z])).sum() / (1 << q)
        best_hi, best_lo = -9, 9
        for b, c in itertools.combinations(range(1, q), 2):
            v = I3_from(S, [0], [b], [c])
            best_hi, best_lo = max(best_hi, v), min(best_lo, v)
        ys.append((best_lo, best_hi))
    print('  threshold', ' '.join('q=%d %.5f %.5f' % (q, lo, hi) for q, (lo, hi) in zip(qs, ys)))
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.plot(qs, [lo for lo, hi in ys], 'o-', ms=3, color=RED, label='smallest over triples')
    ax.plot(qs, [hi for lo, hi in ys], 'o-', ms=3, color=BLUE, label='largest')
    ax.plot(qs, [(12 + 0) / (12 * q * q) for q in qs], '--', color=GREY, label='$1/q^2$, the term $abc$')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('$q$ (classes mod $q$ on a chain)')
    ax.set_ylabel('$-I_3$ per coset')
    ax.legend(fontsize=7)
    save(fig, 'threshold')


def fig_cosets():
    dims_list = [(4,), (6,), (8,), (9,), (10,), (2, 2), (2, 2, 2), (2, 4), (3, 3)]
    vals = []
    for dims in dims_list:
        S = table(dims)
        q = int(np.prod(dims))
        best = 9.0
        for a in range(1, 1 << q):
            for b in range(a + 1, 1 << q):
                if a & b:
                    continue
                c = b + 1
                rest = ((1 << q) - 1) & ~(a | b)
                c = rest
                while c:
                    if c > b:
                        v = S[a | b] + S[a | c] + S[b | c] - S[a] - S[b] - S[c] - S[a | b | c]
                        best = min(best, v)
                    c = (c - 1) & rest
        vals.append(best)
    print('  cosets', ' '.join('%s %.4f' % (d, v) for d, v in zip(dims_list, vals)))
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    ax.bar(range(len(vals)), vals, color=RED, alpha=0.7)
    ax.set_xticks(range(len(vals)), ['$\\times$'.join(str(d) for d in dims) for dims in dims_list])
    ax.set_xlabel('quotient group, as a product of cyclic groups')
    ax.set_ylabel('smallest $-I_3$ per coset')
    save(fig, 'cosets')


def gauss(f):
    f = np.minimum(f, 1 - f)
    return f * L2 - f - (1 - f) * np.log1p(-f)


def fig_filling():
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    F = np.linspace(0.0, 0.75, 200)
    ax.plot(F, 3 * gauss(2 * F / 3) - 3 * gauss(F / 3) - gauss(F), color=GREEN, label='random regions')
    V = 384
    xs, ys, es = [], [], []
    for x in (0.15, 0.3, 0.45, 0.6, 0.75):
        m = int(x * V / 3)
        idx = [list(range(k * m, (k + 1) * m)) for k in range(3)]
        vals = []
        for _ in range(60):
            n = rng.integers(0, 2, V)
            S = lambda Z: ent(np.linalg.eigvalsh(torus_c((V,), np.array(Z), n))).sum()
            vals.append(I3_from(S, *idx) / V)
        xs.append(3 * m / V)
        ys.append(np.mean(vals))
        es.append(np.std(vals) / np.sqrt(len(vals)))
    ax.errorbar(xs, ys, es, marker='o', ms=3, color=BLUE, label='adjacent intervals (sampled)')
    xs, ys = [], []
    for q in (4, 6, 8, 12):
        els, Fm = group((q,))
        bits = ((np.arange(1 << q)[:, None] >> np.arange(q)) & 1).astype(float)
        C = np.einsum('sk,ka,kb->sab', bits, Fm.conj(), Fm, optimize=True)
        S = lambda Z: ent(np.linalg.eigvalsh(C[:, Z][:, :, Z])).sum() / (1 << q) / q
        xs.append(3 / q)
        ys.append(I3_from(S, [0], [1], [2]))
    ax.plot(xs, ys, 's-', ms=4, color=RED, label='three residue classes mod $q$')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('total filling')
    ax.set_ylabel('$-I_3/V$')
    ax.legend(fontsize=7)
    save(fig, 'filling')


def fig_random():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.7))
    f = np.linspace(0, 1, 300)
    a.plot(f, gauss(f), color='k', label='$g$')
    h = np.minimum(f, 1 - f)
    for t, c in [(0.0, BLUE), (0.2, ORANGE), (0.35, GREEN), (0.5, RED)]:
        a.plot(f, h * (1 - np.maximum(h, t)) * 0.5, color=c, lw=0.9, label='$r_{%.2g}/2$' % t)
    a.set_xlabel('$f$')
    a.legend(fontsize=7)
    n = 120
    M = np.full((n, n), np.nan)
    low = 9.0
    for i, x in enumerate(np.linspace(0, 0.5, n)):
        for j, c in enumerate(np.linspace(0, 1, n)):
            if 2 * x + c <= 1:
                v = gauss(2 * x) + 2 * gauss(x + c) - 2 * gauss(x) - gauss(c) - gauss(2 * x + c)
                M[j, i] = v
                low = min(low, v)
    print('  random: smallest -I3 on the grid', low)
    im = b.imshow(M, origin='lower', extent=[0, 0.5, 0, 1], aspect='auto', cmap='viridis')
    b.set_xlabel('$a=b$')
    b.set_ylabel('$c$')
    fig.colorbar(im, ax=b, label='$-I_3/V$')
    save(fig, 'random')


def fig_surround():
    fig, axs = plt.subplots(1, 2, figsize=(5.4, 2.6))
    pts = [(np.sin(2 * np.pi * i / 7), np.cos(2 * np.pi * i / 7)) for i in range(7)]
    for ax, T, tri, title in [(axs[0], [0, 2, 4, 5], [0, 2, 4], 'surrounds the centre'),
                              (axs[1], [0, 1, 2, 3], None, 'inside a half circle')]:
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color=GREY, lw=0.8))
        hull = [pts[i] for i in T]
        ax.add_patch(plt.Polygon(hull, color=BLUE, alpha=0.15))
        if tri:
            ax.add_patch(plt.Polygon([pts[i] for i in tri], fill=False, color=ORANGE, lw=2))
        for i, (x, y) in enumerate(pts):
            ax.scatter(x, y, s=170, color=BLUE if i in T else 'white', edgecolor='k', zorder=3)
            ax.text(x, y, str(i + 1), ha='center', va='center', color='white' if i in T else 'k', zorder=4)
        ax.plot(0, 0, '+', color=RED, ms=9, zorder=5)
        ax.set_title(title)
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect('equal')
        ax.axis('off')
    save(fig, 'surround')


def fig_shots():
    K, q = 24, 4
    V = K * q
    dims = (q // 2, q // 2, K)
    els, F = group((2, 2))
    bits = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(float)
    C = np.einsum('sk,ka,kb->sab', bits, F.conj(), F)
    states = rng.integers(0, 16, K)
    Ms = [10 ** 2, 3 * 10 ** 2, 10 ** 3, 10 ** 4, 10 ** 5]
    ys, es = [], []
    full = np.zeros((V, V), dtype=complex)
    for k, s in enumerate(states):
        full[np.ix_(range(k * 4, k * 4 + 4), range(k * 4, k * 4 + 4))] = C[s]
    regs = [[k * 4 + i for k in range(K)] for i in range(3)]

    def value(M):
        def S(Z):
            X = M[np.ix_(Z, Z)]
            return ent(np.clip(np.linalg.eigvalsh(X), 0, 1)).sum()
        return I3_from(S, *regs) / K
    truth = value(full)
    for m in Ms:
        vals = []
        for _ in range(8):
            noise = (rng.standard_normal((V, V)) + 1j * rng.standard_normal((V, V))) / np.sqrt(8 * m)
            noise = (noise + noise.conj().T) / np.sqrt(2)
            vals.append(value(full + noise))
        ys.append(np.mean(vals))
        es.append(np.std(vals))
    print('  shots truth %.4f' % truth, ' '.join('%d %.4f' % (m, y) for m, y in zip(Ms, ys)))
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    ax.errorbar(Ms, ys, es, marker='o', ms=3, color=BLUE)
    ax.axhline(truth, color=GREY, lw=0.8, label='exact correlations')
    ax.axhline(0, color=RED, lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('runs per correlation')
    ax.set_ylabel('$-I_3$ per unit cell')
    ax.legend(fontsize=7, loc='lower right')
    save(fig, 'shots')


def fig_sizes():
    from arb_sizes import minus_i3, cases
    out = {}
    for V in (64, 128, 256, 512):
        for name, (A, B, C) in cases(V).items():
            v, e, p = minus_i3(V, A, B, C, 40000)
            out.setdefault(name, []).append(((3 + len(C)) / V, v / p, e / p))
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    for (name, rows), color in zip(out.items(), [BLUE, RED, GREEN]):
        F, r, e = zip(*rows)
        ax.errorbar(F, r, e, marker='o', ms=3, color=color, label=name)
        print('  sizes', name, ' '.join('%.3f:%.3f' % (x, y) for x, y in zip(F, r)))
    ax.axhline(1, color=GREY, lw=0.8)
    ax.set_xlabel('total filling $F$')
    ax.set_ylabel('$\\langle -I_3\\rangle$ / leading term')
    ax.legend(fontsize=7)
    save(fig, 'sizes')


def fig_renyi():
    qs = list(range(6, 19, 2))
    vn, r2 = [], []
    for V in qs:
        els, F = group((V,))
        S = lambda Z: averages(F, Z, V)
        v = I3_from(S, [0], [1], [3])
        vn.append(v[2] * V * V)
        r2.append(v[3] * V * V)
    print('  renyi V^2(-I3): vN', ' '.join('%.3f' % x for x in vn), '| R2', ' '.join('%.3f' % x for x in r2))
    from renyi_limit import von_neumann, sampled_part, exact_part
    big = [36, 72, 144, 288]
    vb = [von_neumann(V, 200000)[0] for V in big]
    rb = [-(exact_part(V) + sampled_part(V, 200000)[0]) * V * V for V in big]
    print('  renyi large', ' '.join('%.3f' % x for x in vb), '|', ' '.join('%.3f' % x for x in rb))
    vn, r2, qs = vn + vb, r2 + rb, qs + big
    fig, ax = plt.subplots(figsize=(5.0, 2.7))
    ax.set_xscale('log')
    ax.plot(qs, vn, 'o-', ms=3, color=BLUE, label='von Neumann')
    ax.plot(qs, r2, 'o-', ms=3, color=RED, label='Rényi, order 2')
    ax.axhline(1, color=BLUE, ls='--', lw=0.8)
    ax.axhline(-6, color=RED, ls='--', lw=0.8)
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('$V$ (sites 0, 1, 3 of a ring)')
    ax.set_ylabel('$V^2\\times(-I_3)$')
    ax.legend(fontsize=7)
    save(fig, 'renyi')


def fig_intervals():
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for V, color, shots in [(128, ORANGE, 300), (384, BLUE, 80)]:
        xs, ys, es = [], [], []
        for x in (0.2, 0.35, 0.5, 0.65, 0.8, 0.9):
            m = int(x * V / 3)
            idx = [list(range(k * m, (k + 1) * m)) for k in range(3)]
            vals = []
            for _ in range(shots):
                n = rng.integers(0, 2, V)
                S = lambda Z: ent(np.linalg.eigvalsh(torus_c((V,), np.array(Z), n))).sum()
                vals.append(I3_from(S, *idx) / V)
            xs.append(3 * m / V)
            ys.append(np.mean(vals))
            es.append(np.std(vals) / np.sqrt(shots))
        ax.errorbar(xs, ys, es, marker='o', ms=3, color=color, label='$V=%d$' % V)
        print('  intervals V', V, ' '.join('%.2f:%.5f(%.5f)' % t for t in zip(xs, ys, es)))
    ax.axhline(0, color=RED, lw=0.8)
    ax.set_xlabel('total filling of three adjacent intervals')
    ax.set_ylabel('$-I_3/V$')
    ax.legend()
    save(fig, 'intervals')


if __name__ == '__main__':
    names = sys.argv[1:] or ['regions', 'map', 'energy', 'partitions', 'binary', 'boxes', 'scatter', 'curves',
                             'error', 'concentration', 'star', 'graphcheck', 'mmi', 'dT', 'facets',
                             'sublattice', 'threshold', 'cosets', 'filling', 'random', 'surround', 'shots',
                             'sizes', 'renyi', 'intervals']
    for name in names:
        globals()['fig_' + name]()
