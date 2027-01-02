"""Слои резины между жёсткими поверхностями: плоский, кольцевой, конический, сферический.

Статья: products/calculation/plane-axisymmetric-problems.qmd. Модуль сжатия E_c = (P/A)/(Δ/h).
Φ — фактор формы: полоса шириной 2b — b/h, диск — R/2h, кольцо — (R2 − R1)/2h.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import ive

from . import axife as fe


def strip(Phi, G=1.0):
    """Длинная полоса (плоская деформация)."""
    return G * (4 + 4 * np.asarray(Phi, float)**2)


def disk(Phi, G=1.0):
    """Сплошной диск."""
    return G * (3 + 6 * np.asarray(Phi, float)**2)


def ring_factor(alpha):
    """c(α) в E_c = c·G·Φ² для тонкого кольца, α = R1/R2."""
    a = np.asarray(alpha, float)
    return 6 * (1 + a**2 + (1 - a**2) / np.log(a)) / (1 - a)**2


def disk_bessel(Phi, G, K):
    """Тонкий сжимаемый диск (только давление)."""
    x = 2 * Phi * np.sqrt(12 * G / K)
    return K * (1 - 2 * ive(1, x) / (x * ive(0, x)))


def cone(E_flat, beta_deg, G=1.0, base=3.0):
    """Конический слой той же проекции и вертикальной толщины: E_flat = base·G + часть от давления."""
    b = np.radians(beta_deg)
    return G * (base + np.tan(b)**2) + (E_flat - base * G) / np.cos(b)**4


def sphere_axial(R1, R2, G=1.0):
    """Осевая жёсткость полусферического слоя (половина сплошного сферического)."""
    a = R1 / R2
    D = 5 - 4.5 * (a**-2 + a**2) + 2 * (a**3 + a**-3)
    return 6 * np.pi * G * R2 * (a**-2 - a**3) / D


def sphere_torsion(R1, R2, G=1.0):
    """Крутильная жёсткость полусферического слоя."""
    return 4 * np.pi * G / (R1**-3.0 - R2**-3.0)


def corner_exponent(angle_deg):
    """λ в u ~ ρ^λ у кромки «приклеено — свободно» с углом резины angle (несжимаемая, плоская деформация)."""
    w = np.radians(angle_deg)
    f = lambda q: np.cos(q * w) - q * np.sin(w)
    return 1.0 if f(1 - 1e-9) >= 0 else brentq(f, 1e-3, 1 - 1e-9)


# --- Численные решения (толщина h = 1, осадка 1) --------------------------------

def _mid(b):
    return lambda q: q - b * np.sin(2 * np.pi * q) / (2 * np.pi)


def solve_flat(kind, Phi, alpha=0.0, G=1.0, K=np.inf, nz=6, nr=None, recess=0.0):
    """Половина толщины слоя. kind: strip, disk, ring. recess — вогнутость свободной
    кромки (стрелка параболы в долях h). Возвращает E_c (по площади у металла) и решение."""
    r1, r2 = {"strip": (0, Phi), "disk": (0, 2 * Phi), "ring": (2 * Phi * alpha / (1 - alpha), 2 * Phi / (1 - alpha))}[kind]
    nr = nr or int(np.clip(6 * (r2 - r1), 8, 60))
    g = (lambda s: 1 - (1 - s)**1.6) if r1 == 0 else _mid(0.6)
    z = lambda t: 0.5 * (1 - (1 - t)**1.5)
    m = fe.mesh(lambda s, t: (r1 + (r2 - r1) * g(s) - recess * (1 - 4 * z(t)**2) * s**4, z(t)), nr, nz)
    mid, top, axis, every = m.side("t0"), m.side("t1"), m.side("s0"), np.arange(len(m.xy))
    fixed = [(mid, 2, 0), (top, 0, 0), (top, 2, -0.5), (every, 1, 0)] + ([(axis, 0, 0)] if r1 == 0 else [])
    sol = fe.solve(m, G, fixed, K=K, plane=kind == "strip")
    return 4 * sol.energy2 / (2 * r2) if kind == "strip" else 2 * sol.energy2 / (np.pi * (r2**2 - r1**2)), sol


def solve_cone(r1, r2, beta_deg, G=1.0, K=np.inf, n=8):
    """Конический слой с вертикальной толщиной 1; осадка вертикальная. E_c по площади проекции."""
    tb, c = np.tan(np.radians(beta_deg)), np.cos(np.radians(beta_deg))
    nr = int(np.clip(5 * (r2 - r1) / c, 12, 60))
    g = _mid(0.5) if r1 > 0 else (lambda s: 1 - (1 - s)**1.6)
    m = fe.mesh(lambda s, t: (r1 + (r2 - r1) * g(s), t + (r1 + (r2 - r1) * g(s)) * tb), nr, n, bias_t=0.6)
    bot, top, axis, every = m.side("t0"), m.side("t1"), m.side("s0"), np.arange(len(m.xy))
    fixed = [(bot, 0, 0), (bot, 2, 0), (top, 0, 0), (top, 2, -1), (every, 1, 0)] + ([(axis, 0, 0)] if r1 == 0 else [])
    sol = fe.solve(m, G, fixed, K=K)
    return sol.energy2 / (np.pi * (r2**2 - r1**2)), sol


def solve_sphere(R1, R2, mode="axial", closed=False, G=1.0, K=np.inf, n=8):
    """Полусферический слой. closed=True — половина полного сферического слоя (сечение —
    плоскость антисимметрии), False — свободная кромка. mode: axial, torsion. Жёсткость и решение."""
    nt = int(np.clip(np.pi * (R1 + R2) / (R2 - R1), 10, 60))
    e = (lambda t: t) if closed else (lambda t: 1 - (1 - t)**1.6)
    rad = lambda s: R1 + (R2 - R1) * _mid(0.5)(s)
    m = fe.mesh(lambda s, t: (rad(s) * np.sin(np.pi / 2 * e(t)), rad(s) * np.cos(np.pi / 2 * e(t))), n, nt)
    i, o, axis, edge = (m.side(k) for k in ("s0", "s1", "t0", "t1"))
    fixed = [(o, c, 0) for c in range(3)] + [(axis, 0, 0), (axis, 1, 0), (i, 0, 0)]
    fixed += [(i, 2, 1), (np.arange(len(m.xy)), 1, 0)] if mode == "axial" else [(i, 2, 0), (i, 1, m.xy[i, 0])]
    sol = fe.solve(m, G, fixed + ([(edge, 0, 0)] if closed else []), K=K)
    return sol.energy2, sol
