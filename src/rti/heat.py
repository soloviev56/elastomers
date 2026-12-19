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


def plate_eigenvalues(Bi, terms=40):
    """Корни μₙ уравнения μ·tg μ = Bi, n = 1..terms (μₙ ∈ ((n−1)π, (n−½)π))."""
    from scipy.optimize import brentq
    return np.array([brentq(lambda m: m * np.tan(m) - Bi,
                            i * np.pi + 1e-12, i * np.pi + np.pi / 2 - 1e-12)
                     for i in range(terms)])


def plate_center_ratio_conv(t, L, a, k, h, terms=40):
    """Безразмерный недогрев центра θ = (T − T_среды)/(T₀ − T_среды) пластины
    толщиной L, нагреваемой с обеих сторон средой с коэффициентом
    теплоотдачи h, Вт/(м²·К); k — теплопроводность, a — температуропроводность.
    Полный ряд: θ = Σ Cₙ·exp(−μₙ²·a·t/l²), l = L/2, Cₙ = 4 sin μₙ/(2μₙ + sin 2μₙ).
    Для прямоугольного бруска θ — произведение θ трёх пластин."""
    l = L / 2
    mu = plate_eigenvalues(h * l / k, terms)
    C = 4 * np.sin(mu) / (2 * mu + np.sin(2 * mu))
    return float(np.sum(C * np.exp(-mu**2 * a * t / l**2)))
