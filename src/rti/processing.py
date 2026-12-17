"""Переработка: течение между пластинами и безразмерные числа.

Течение между параллельными пластинами, одна из которых движется со
скоростью V (вынужденное течение + поток под давлением), — простейшая
модель канала червяка, зазора смесителя и межвалкового зазора (Тадмор и
Гогос, 1984, разд. 10.2). Безразмерные числа — по Марку и др. (2011,
гл. 6, разд. VIII.B). Единицы — СИ.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


# --- ньютоновская жидкость -------------------------------------------------

def plate_flow_newtonian(V, H, mu, dPdz):
    """Расход на единицу ширины q = VH/2 − H³/(12μ)·dP/dz, м²/с (ур. 10.2-7)."""
    return V * H / 2 - H**3 / (12 * mu) * dPdz


def closed_outlet_gradient(V, H, mu):
    """Наибольший градиент давления (q = 0, «закрытый выход»): 6μV/H² (ур. 10.2-14)."""
    return 6 * mu * V / H**2


def velocity_profile_newtonian(xi, qp_qd):
    """Безразмерный профиль v/V = ξ + 3ξ(1 − ξ)·q_p/q_d, ξ = y/H (ур. 10.2-6, 10.2-10)."""
    xi = np.asarray(xi, dtype=float)
    return xi + 3 * xi * (1 - xi) * qp_qd


# --- степенная жидкость ------------------------------------------------------

def _lambda_power_law(n, G):
    """Точка нулевого напряжения λ из условия u(1) = 1 для
    |u'|^(n−1)u' = 6G(ξ − λ) (ур. 10.2-18 — 10.2-20)."""
    m = 1.0 / n
    c = 6.0 * G

    def u1(lam):
        return (math.copysign(1.0, c) * abs(c) ** m
                * (abs(1 - lam) ** (m + 1) - abs(lam) ** (m + 1))
                / (m + 1) - 1.0)

    b = 2.0
    while u1(-b) * u1(b) > 0:        # при малых |G| точка λ уходит далеко
        b *= 2.0
    return brentq(u1, -b, b, xtol=1e-14, rtol=1e-14)


def plate_flow_power_law(n, G):
    """Безразмерный расход q/q_d для степенной жидкости между пластинами.

    G = H^(n+1)/(6 m V^n)·dP/dz (ур. 10.2-19); для n = 1 G = −q_p/q_d,
    q/q_d = 1 − G. Возвращает (q/q_d, функция профиля u(ξ))."""
    if G == 0:
        return 1.0, lambda xi: np.asarray(xi, dtype=float)
    m = 1.0 / n
    c = 6.0 * G
    lam = _lambda_power_law(n, G)

    def du(xi):
        x = c * (xi - lam)
        return math.copysign(abs(x) ** m, x)

    def u(xi):
        xi = np.atleast_1d(np.asarray(xi, dtype=float))
        out = np.array([quad(du, 0.0, x, points=[lam] if 0 < lam < x else None)[0]
                        for x in xi])
        return out if out.size > 1 else out[0]

    pts = [lam] if 0 < lam < 1 else None
    first_moment = quad(lambda x: x * du(x), 0.0, 1.0, points=pts)[0]
    return 2.0 * (1.0 - first_moment), u


def closed_outlet_G(n):
    """Безразмерный градиент давления при закрытом выходе (q = 0)."""
    return brentq(lambda G: plate_flow_power_law(n, G)[0], 1e-3, 50.0, xtol=1e-12)


# --- безразмерные числа и теплота -------------------------------------------

def reynolds(rho, V, L, eta):
    """Re = ρVL/η — отношение сил инерции к вязким."""
    return rho * V * L / eta


def peclet(V, L, rho, cp, k):
    """Pe = VLρc_p/k — отношение конвективного переноса тепла к теплопроводности."""
    return V * L * rho * cp / k


def brinkman(eta, V, k, theta):
    """Br = ηV²/(kΘ) — отношение вязкого тепловыделения к теплопроводности
    при характерной разности температур Θ."""
    return eta * V**2 / (k * theta)


def viscous_heating_power_law(K, n, gamma_dot):
    """Мощность диссипации в простом сдвиге τ·γ̇ = K·γ̇^(n+1), Вт/м³."""
    return K * gamma_dot ** (n + 1)


def adiabatic_heating_rate(q_v, rho, cp):
    """Скорость адиабатического разогрева dT/dt = q_v/(ρc_p), К/с."""
    return q_v / (rho * cp)


def viscosity_temperature_scale(Ea, T):
    """Температурный масштаб вязкости 1/b, К, где b = −d ln η/dT = E_a/(RT²)
    (закон Аррениуса; E_a в Дж/моль, T в К)."""
    from scipy.constants import R
    return R * T**2 / Ea


def scale_factor(volume_large, volume_small):
    """Линейный масштаб геометрически подобных машин по отношению объёмов."""
    return (volume_large / volume_small) ** (1.0 / 3.0)
