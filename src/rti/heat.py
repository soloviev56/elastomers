"""Аналитические решения 1D нестационарной теплопроводности (пластина, цилиндр).

Граничные условия 1-го рода (постоянная температура на поверхности),
начальное условие — однородное T0. Константа температуропроводности a, м^2/с.
Портировано из расчёта пользователя (папка «Расчеты/Vulcan/teplo»).
"""
from __future__ import annotations

import numpy as np
from scipy.special import jv, jn_zeros


def plate_temperature(x, t, L, a, T0_c, T1_c, terms=50):
    """T(x,t) для пластины 0..L; границы при T1_c, начальная T0_c."""
    x = np.asarray(x, dtype=float)
    if np.isscalar(t) and t <= 0:
        return np.full_like(x, T0_c)
    series = np.zeros_like(x)
    for n in range(terms):
        lam = (2 * n + 1) * np.pi / L
        series += (1.0 / (2 * n + 1)) * np.sin(lam * x) * np.exp(-a * lam ** 2 * t)
    return T1_c - (4.0 * (T1_c - T0_c) / np.pi) * series


def cylinder_temperature(r, t, R, a, T0_c, T1_c, terms=10):
    """T(r,t) для цилиндра радиусом R; поверхность T1_c, начальная T0_c."""
    r = np.asarray(r, dtype=float)
    if np.isscalar(t) and t <= 0:
        return np.full_like(r, T0_c)
    zeros = jn_zeros(0, terms)
    T = np.zeros_like(r) + T1_c
    for n in range(terms):
        lam = zeros[n] / R
        An = 2.0 * (T0_c - T1_c) / (R * lam * jv(1, lam * R))
        T += An * jv(0, lam * r) * np.exp(-a * lam ** 2 * t)
    return T


def plate_center_temperature(t, L, a, T0_c, T1_c, terms=50):
    """Температура центра пластины как функция времени t (массив)."""
    t = np.asarray(t, dtype=float)
    T = np.asarray(plate_temperature(np.full_like(t, L / 2.0), t, L, a,
                                     T0_c, T1_c, terms), dtype=float)
    T = np.atleast_1d(T).astype(float)
    T[t <= 0] = T0_c
    return T
