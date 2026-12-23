"""Диффузия и проницаемость: мембрана, слои, пластинки, выцветание, набухание.

Единицы согласованные: D — в (длина²/время), толщина и время — в тех же.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import erfc


# --- Мембрана ------------------------------------------------------------------

def time_lag(l, D):
    """Время запаздывания Дейнеса: l²/(6D)."""
    return l**2 / (6 * D)


def permeated(fo, n=200):
    """Прошедшее через мембрану количество, делённое на l·c₁; fo = Dt/l²."""
    k = np.arange(1, n + 1)
    fo = np.asarray(fo, dtype=float)
    s = ((-1.0)**k / k**2 * np.exp(-k**2 * np.pi**2 * fo[..., None])).sum(axis=-1)
    return fo - 1 / 6 - 2 / np.pi**2 * s


def layers(l, P):
    """Проницаемость многослойной стенки: Σl / Σ(l/P)."""
    l, P = np.asarray(l, dtype=float), np.asarray(P, dtype=float)
    return l.sum() / (l / P).sum()


def platelets(phi, aspect):
    """P/P₀ при пластинках поперёк потока (Нильсен): (1 − φ)/(1 + αφ/2), α — длина к толщине."""
    return (1 - phi) / (1 + aspect * phi / 2)


# --- Миграция ------------------------------------------------------------------

def bloom_mass(t, excess, D):
    """Масса, вышедшая на единицу поверхности: 2·(c₀ − c_s)·√(Dt/π)."""
    return 2 * excess * np.sqrt(D * np.asarray(t, dtype=float) / np.pi)


def fastest_bloom_ratio(E_D, H):
    """c_s/c₀ при температуре самого быстрого выцветания: E_D/(E_D + 2ΔH)."""
    return E_D / (E_D + 2 * H)


def couple(x, t, D, c_left=1.0, c_right=0.0):
    """Профиль между двумя толстыми слоями, граница при x = 0."""
    return c_right + (c_left - c_right) / 2 * erfc(np.asarray(x, dtype=float) / (2 * np.sqrt(D * t)))


# --- Поглощение при D(c) -------------------------------------------------------

def uptake(times, a=0.0, desorption=False, n=100):
    """Доля поглощения (или потери) пластиной с двух сторон, D = D₀·exp(a·c/c∞).

    times — D₀t/L²; координата отсчитывается от поверхности до середины."""
    h = 0.5 / n
    surface, start = (0.0, 1.0) if desorption else (1.0, 0.0)

    def rhs(_, u):
        v = np.concatenate(([surface], u))
        # поток через грань: разность ∫D dc, поэтому схема точна и при сильном D(c)
        phi = v if a == 0 else np.expm1(a * v) / a
        gap = np.full(n, h)
        gap[0] = h / 2
        flux = np.append(-np.diff(phi) / gap, 0.0)
        return -np.diff(flux) / h

    times = np.asarray(times, dtype=float)
    sol = solve_ivp(rhs, (0, times[-1]), np.full(n, start), method="LSODA", t_eval=times,
                    lband=1, uband=1, rtol=1e-6, atol=1e-8)
    return np.abs(sol.y.mean(axis=0) - start)
