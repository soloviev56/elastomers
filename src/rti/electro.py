"""Электрические свойства резин: поляризация, проводимость, пробой, перколяция техуглерода.

Все величины — в СИ: удельное сопротивление Ом·м, поле В/м, частота Гц.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import epsilon_0


def debye(f, eps_s, eps_inf, tau):
    """Проницаемость ε′ и коэффициент потерь ε″ для одного времени релаксации tau, с."""
    x = 2 * np.pi * np.asarray(f, float) * tau
    d = eps_s - eps_inf
    return eps_inf + d / (1 + x**2), d * x / (1 + x**2)


def charge_time(rho, eps):
    """Время утечки заряда τ = ε₀ερ, с."""
    return epsilon_0 * np.asarray(eps, float) * rho


def conduction_loss(f, rho, eps):
    """Вклад сквозной проводимости в tg δ: 1/(2πf ε₀ε ρ)."""
    return 1 / (2 * np.pi * np.asarray(f, float) * charge_time(rho, eps))


def loss_power(f, E, eps, tan_d):
    """Тепло в единице объёма, Вт/м³ (E — действующее значение поля)."""
    return 2 * np.pi * f * epsilon_0 * eps * tan_d * np.asarray(E, float) ** 2


def coaxial_field(r, U, r1, r2):
    """Поле в изоляции кабеля на радиусе r, В/м; r1 — жила, r2 — экран."""
    return U / (np.asarray(r, float) * np.log(r2 / r1))


def void_field(E, eps, shape="flat"):
    """Поле в воздушной поре: плоская щель поперёк поля — εE, шар — 3ε/(2ε+1)·E."""
    return E * (eps if shape == "flat" else 3 * eps / (2 * eps + 1))


def volume_fraction(phr, rho_rubber, rho_filler=1800.0):
    """Объёмная доля наполнителя в смеси «каучук + наполнитель»."""
    v = np.asarray(phr, float) / rho_filler
    return v / (v + 100 / rho_rubber)


def phr_for(phi, rho_rubber, rho_filler=1800.0):
    """Обратная задача: масс. ч. наполнителя по объёмной доле."""
    phi = np.asarray(phi, float)
    return phi / (1 - phi) * 100 / rho_rubber * rho_filler


def janzen_threshold(dbp, rho_filler=1.8):
    """Порог протекания по Янцену: φ_c = 1/(1 + 4ρν); dbp — см³/г, rho_filler — г/см³."""
    return 1 / (1 + 4 * rho_filler * np.asarray(dbp, float))


def percolation(phi, phi_c, sigma0, t=2.0):
    """Проводимость выше порога: σ = σ₀[(φ − φ_c)/(1 − φ_c)]^t, ниже порога — 0."""
    x = np.clip((np.asarray(phi, float) - phi_c) / (1 - phi_c), 0, None)
    return sigma0 * x**t


def tube_resistance(rho, length, r_in, r_out):
    """Сопротивление трубки вдоль оси, Ом."""
    return rho * length / (np.pi * (r_out**2 - r_in**2))
