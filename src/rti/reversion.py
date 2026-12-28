"""Реверсия: последовательные реакции с устойчивым остатком и компенсацией.

Схема: предшественник –k→ лабильная сшивка; лабильная –k_s→ устойчивая,
лабильная –k_b→ распад. Обозначения: k_r = k_s + k_b, r = k_r/k,
s = k_s/k_r — доля укоротившихся сшивок, θ = k·t — безразмерное время.
Густота x отнесена к числу сшивок, которое дал бы весь предшественник.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares


def effective_share(s, eta=0.0):
    """Доля сохранённых сшивок, если антиреверсант восполняет долю η распавшихся."""
    return s + (1 - s) * eta


def density(theta, r, s=0.0):
    """Густота сетки x(θ) = s(1 − e^{−θ}) + (1 − s)·(e^{−rθ} − e^{−θ})/(1 − r)."""
    th = np.clip(np.asarray(theta, dtype=float), 0.0, None)
    labile = th * np.exp(-th) if abs(r - 1) < 1e-9 else (np.exp(-r * th) - np.exp(-th)) / (1 - r)
    return s * -np.expm1(-th) + (1 - s) * labile


def theta_max(r, s=0.0):
    """Время максимума: θ = ln[1 + (1 − r)/((1 − s) r)]/(1 − r); без реверсии — ∞."""
    b = (1 - s) * r
    if b <= 0:
        return np.inf
    return 1 / b if abs(r - 1) < 1e-9 else np.log1p((1 - r) / b) / (1 - r)


def density_max(r, s=0.0):
    """Наибольшая достижимая густота; при s = 0 равна r^{r/(1 − r)}."""
    th = theta_max(r, s)
    return 1.0 if np.isinf(th) else float(density(th, r, s))


def theta_rise(r, s=0.0, level=0.9):
    """Время достижения доли level от максимума на подъёме (θ90 при level = 0,9)."""
    top, th = density_max(r, s), theta_max(r, s)
    return brentq(lambda y: density(y, r, s) - level * top, 0, min(th, 60.0))


def theta_loss(r, s=0.0, loss=0.05):
    """Время, к которому после максимума потеряна доля loss; ∞, если столько не теряется."""
    top = density_max(r, s)
    if s >= (1 - loss) * top or r <= 0:
        return np.inf
    a = theta_max(r, s)
    return brentq(lambda y: density(y, r, s) - (1 - loss) * top, a, a + 60 / r)


def fit_torque(t, M, stable=True, p0=None):
    """МНК для M = M_L + ΔM·x(k(t − t_i); k_r/k, s). Параметры: t_i, k, k_r, M_L, ΔM, s.

    stable = False закрепляет s = 0. Возвращает (параметры, СКО, результат least_squares)."""
    t, M = np.asarray(t, dtype=float), np.asarray(M, dtype=float)
    def model(p):
        s = p[5] if stable else 0.0
        return p[3] + p[4] * density(p[1] * (t - p[0]), p[2] / p[1], s)
    p0 = [t[0] + 1, 0.5, 0.02, M.min(), np.ptp(M), 0.3] if p0 is None else list(p0)
    lo, hi = [0, 1e-3, 1e-6, 0, 0, 0], [30, 20, 1, 5, 10, 1]
    m = 6 if stable else 5
    res = least_squares(lambda p: model(p) - M, p0[:m], bounds=(lo[:m], hi[:m]), x_scale=np.maximum(p0[:m], 1e-2))
    p = res.x if stable else np.append(res.x, 0.0)
    return p, float(np.sqrt(np.mean(res.fun**2))), res
