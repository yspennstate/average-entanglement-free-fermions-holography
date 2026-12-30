"""Figure for the random Gaussian theorem."""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from gaussian_haar import S, monte_carlo
from gaussian_mixture import solve

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'fig')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
BLUE, ORANGE, GREEN, RED, GREY = '#1f5fa8', '#d9822b', '#2e8b57', '#b33a3a', '#999999'
rng = np.random.default_rng(12)

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.7))
f = np.linspace(0, 0.5, 200)
g = (np.log(2) - 1) * f + (f - 1) * np.log1p(-f)
a.plot(f, g, color='k', lw=1, label='limit $g(f)$')
for V, col, samples in ((8, ORANGE, 20000), (40, BLUE, 2000)):
    v = np.arange(V // 2 + 1)
    a.plot(v / V, [float(S(int(k), V)) / V for k in v], color=col, lw=0.8, label='exact, $V=%d$' % V)
    mc = monte_carlo(V, samples, rng)
    a.plot(v / V, mc / V, 'o', ms=3, color=col, mfc='none')
a.set_xlabel('filling $v/V$')
a.set_ylabel('average entropy per mode')
a.legend(frameon=False)
for V, col in ((10, ORANGE), (20, GREEN), (40, BLUE)):
    w = solve(V)
    assert min(w) > 0
    b.semilogy(range(1, len(w) + 1), [float(x) for x in w], 'o-', ms=3, lw=0.8, color=col, label='$V=%d$' % V)
b.set_xlabel('$k$ (perfect tensor on $2k$ modes)')
b.set_ylabel('weight $w_k$')
b.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'gauss.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(os.environ.get('PREVIEW', OUT), 'gauss_preview.png'), dpi=110, bbox_inches='tight')
print('figure gauss')
