"""One eigenstate, not the average: three single sites 0,1,3 on Z_V.  Fraction of eigenstates with
-I3 < 0, mean V^2(-I3), and the same for the limit law
  Z = (|g_ab g_ac|^2 + |g_ba g_bc|^2 + |g_ca g_cb|^2)/3 + 2 d Re(g_ab g_bc g_ca),
g independent standard complex Gaussians, d a standard real one."""
import itertools

import numpy as np

SITES = np.array([0, 1, 3])


def entropy(C):
    lam = np.clip(np.linalg.eigvalsh(C), 1e-300, 1.0)
    mu = np.clip(1 - lam, 1e-300, 1.0)
    return -(lam * np.log(lam) + mu * np.log(mu)).sum(axis=-1)


def minus_i3(C):
    total = 0
    for r in (1, 2, 3):
        for X in itertools.combinations(range(3), r):
            total = total + (-1) ** r * entropy(C[:, list(X)][:, :, list(X)])
    return total


rng = np.random.default_rng(5)
for V in (64, 256, 1024):
    k = np.arange(V)
    phase = np.exp(2j * np.pi * np.outer(k, SITES) / V)
    values = []
    for _ in range(40):
        occ = rng.integers(0, 2, (1000, V)).astype(float)
        C = np.einsum('sk,ka,kb->sab', occ, phase.conj(), phase, optimize=True) / V
        values.append(minus_i3(C))
    v = np.concatenate(values) * V * V
    print('V=%4d: P(-I3<0) = %.4f, mean V^2(-I3) = %.3f' % (V, (v < 0).mean(), v.mean()), flush=True)
m = 4_000_000
g = (rng.standard_normal((3, m)) + 1j * rng.standard_normal((3, m))) / np.sqrt(2)
ab, bc, ca = g
Z = (abs(ab) ** 2 * abs(ca) ** 2 + abs(ab) ** 2 * abs(bc) ** 2 + abs(ca) ** 2 * abs(bc) ** 2) / 3 \
    + 2 * rng.standard_normal(m) * (ab * bc * ca).real
print('limit law: P(Z<0) = %.4f, mean %.3f' % ((Z < 0).mean(), Z.mean()))
