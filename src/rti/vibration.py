"""Виброизоляция: одномассовая система на вязкоупругой опоре. Частоты в Гц,
eta — тангенс угла потерь опоры, r = f/f0. СИ, если не сказано иное.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

G_ACC = 9.80665


def transmissibility(r, eta):
    """Коэффициент передачи при постоянных жёсткости и tg δ = eta."""
    r = np.asarray(r, float)
    return np.sqrt((1 + eta**2) / ((1 - r**2) ** 2 + eta**2))


def transmissibility_viscous(r, zeta):
    """То же для пружины с параллельным вязким демпфером (zeta — доля критического)."""
    r = np.asarray(r, float)
    c = (2 * zeta * r) ** 2
    return np.sqrt((1 + c) / ((1 - r**2) ** 2 + c))


def transmissibility_modulus(f, f_static, ratio):
    """Коэффициент передачи опоры с комплексной жёсткостью: ratio = k*(f)/k_ст,
    f_static — собственная частота, посчитанная по статической жёсткости."""
    ratio = np.asarray(ratio, complex)
    return np.abs(ratio / (ratio - (np.asarray(f, float) / f_static) ** 2))


def natural_frequency(deflection, stiffening=1.0):
    """f0 по статической осадке (м) и отношению динамической жёсткости к статической."""
    return np.sqrt(stiffening * G_ACC / deflection) / (2 * np.pi)


def static_deflection(f0, stiffening=1.0):
    """Осадка (м), нужная для собственной частоты f0."""
    return stiffening * G_ACC / (2 * np.pi * f0) ** 2


def ratio_for(T, eta):
    """Отношение f/f0 за резонансом, при котором коэффициент передачи равен T < 1."""
    return float(np.sqrt(1 + np.sqrt((1 + eta**2) / T**2 - eta**2)))


def shock_ratio(tau_f0, n=4000):
    """Наибольшее ускорение изолированной массы, делённое на пик полусинусного
    импульса ускорения основания; tau_f0 — длительность импульса, умноженная на f0.
    Без демпфирования (аналитическое решение)."""
    w = 2 * np.pi                       # f0 = 1
    p = np.pi / tau_f0
    t = np.linspace(0, tau_f0, n)
    if abs(p - w) < 1e-9:
        inside = 0.5 * (np.sin(w * t) - w * t * np.cos(w * t))
        v = 0.5 * w * w * t[-1] * np.sin(w * t[-1])
    else:
        c = w * w / (w * w - p * p)
        inside = c * (np.sin(p * t) - p / w * np.sin(w * t))
        v = c * p * (np.cos(p * t[-1]) - np.cos(w * t[-1]))
    after = np.hypot(inside[-1], v / w)
    return float(max(np.abs(inside).max(), after))


def compression_modulus(G, shape):
    """Модуль сжатия привулканизированной детали 3G(1 + 2Φ²)."""
    return 3 * G * (1 + 2 * shape**2)


def cylinder_mount(k, G, h):
    """Диаметр цилиндра высотой h с привулканизированными торцами и жёсткостью k на сжатие."""
    f = lambda d: compression_modulus(G, d / (4 * h)) * np.pi * d**2 / 4 / h - k
    return brentq(f, 1e-4, 10)
