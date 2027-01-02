"""Втулки, кольца и торсионы: жёсткости привулканизированных цилиндрических элементов.

Статья: products/calculation/cylindrical-elements.qmd. R1 < R2 — внутренний и наружный
радиусы резины, L — длина, G — модуль сдвига, K — объёмный модуль (∞ — несжимаемая).
"""

import numpy as np

from . import axife as fe
from .linel import poisson


def axial(R1, R2, L, G, end=0.0):
    """Осевая жёсткость; end — поправка на свободные торцы в долях толщины (обычно 0,22)."""
    return 2 * np.pi * G * (L - end * (R2 - R1)) / np.log(R2 / R1)


def torsion(R1, R2, L, G):
    """Жёсткость при кручении вала относительно обоймы."""
    return 4 * np.pi * G * L / (R1**-2.0 - R2**-2.0)


def washer(R1, R2, h, G):
    """Крутильная жёсткость шайбы (торсиона) между плитами."""
    return np.pi * G * (R2**4 - R1**4) / (2 * h)


def kappa(G, K=np.inf, thin=False):
    """Постоянная плоской задачи: 3 − 4μ (длинная втулка) или 5/3 (короткая, μ = 1/2)."""
    if thin:
        return 5 / 3
    return 1.0 if np.isinf(K) else 3 - 4 * float(poisson(K / G))


def radial_plane(R1, R2, G, kap=1.0):
    """Радиальная жёсткость на единицу длины в плоской задаче."""
    a = R2 / R1
    return 2 * np.pi * G * (1 + kap) / (kap * np.log(a) - (a**2 - 1) / (kap * (a**2 + 1)))


def _lam(R1, R2, L, G, K):
    """λ = βL/2, где β² = 1/R_m² + 12G/(K·h²)."""
    h, Rm = R2 - R1, (R1 + R2) / 2
    return np.sqrt(1 / Rm**2 + 12 * G / (K * h**2)) * L / 2


def radial(R1, R2, L, G, K=np.inf):
    """Радиальная жёсткость втулки конечной длины: вклад давления с утечкой к торцам."""
    s, l = radial_plane(R1, R2, G, kappa(G, thin=True)), radial_plane(R1, R2, G, kappa(G, K))
    x = _lam(R1, R2, L, G, K)
    return L * (s + (l - s) * (1 - np.tanh(x) / x))


def tilt(R1, R2, L, G, K=np.inf):
    """Жёсткость на перекос (карданный момент на радиан)."""
    s, l = radial_plane(R1, R2, G, kappa(G, thin=True)), radial_plane(R1, R2, G, kappa(G, K))
    x = _lam(R1, R2, L, G, K)
    press = 1 - 3 * (x / np.tanh(x) - 1) / x**2
    return (s + (l - s) * press) * L**3 / 12 + np.pi * G * L * R1**2 * (R2**2 + R1**2) / (R2**2 - R1**2)


def solve(mode, R1, R2, L, G, K=np.inf, N=8):
    """Численное решение для половины втулки (z от 0 до L/2): решение и жёсткость.
    mode: axial, torsion, radial, tilt. Единичное перемещение или угол — у вала."""
    nz = int(np.clip(N * L / (4 * (R2 - R1)), N, 60))
    m = fe.mesh(lambda s, t: (R1 + (R2 - R1) * s, L / 2 * (1 - (1 - t)**1.8)), N, nz, bias_s=0.6)
    i, o, mid = (m.side(k) for k in ("s0", "s1", "t0"))
    z, every = m.xy[i, 1], np.arange(len(m.xy))
    fixed = [(o, c, 0.0) for c in range(3)]
    fixed += {"axial": [(every, 1, 0), (mid, 0, 0), (i, 0, 0), (i, 2, 1)],
              "torsion": [(i, 0, 0), (i, 2, 0), (i, 1, R1)],
              "radial": [(mid, 2, 0), (i, 0, 1), (i, 1, -1), (i, 2, 0)],
              "tilt": [(mid, 0, 0), (mid, 1, 0), (i, 0, z), (i, 1, -z), (i, 2, -R1)]}[mode]
    sol = fe.solve(m, G, fixed, K=K, n=int(mode in ("radial", "tilt")))
    return sol, 2 * sol.energy2


def ring_seal(p, R1, R2, G, delta, gap):
    """Кольцо прямоугольного сечения, поджатое на δ = Δ/h, давление p изнутри, без трения.
    gap — зазор до наружной стенки в долях R2. Возвращает σ_z и признак касания стенки."""
    p = np.asarray(p, float)
    a = 1 / ((R2 / R1)**2 - 1)
    touch = delta + p / G * a > 2 * gap
    free = p * a - 3 * G * delta
    wall = G * ((R2 / R1)**2 * (2 * gap - delta) - 3 * delta) - p
    return np.where(touch, wall, free), touch


def seal_stress_r(p, r, R1, R2, G, delta, gap):
    """σ_r в том же кольце (для проверки граничных условий)."""
    _, touch = ring_seal(p, R1, R2, G, delta, gap)
    c1 = R2**2 * (gap - delta / 2) if touch else p / G / 2 / (R1**-2.0 - R2**-2.0)
    return -p + 2 * G * c1 * (R1**-2.0 - r**-2.0)


def spin_stress(rho, omega, R1, R2):
    """Растягивающее напряжение от вращения у вала, обрезиненного снаружи."""
    return rho * omega**2 * (R2**2 - R1**2) / 2
