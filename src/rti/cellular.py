"""Пористые, маканые и прорезиненные изделия: жёсткость пен, плёнка на форме и на ткани, оболочки.

φ — доля твёрдого вещества (плотность пены, делённая на плотность резины). Единицы — СИ.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import R, atm, g as G0


def open_modulus(phi, E_s):
    """Модуль пены с открытыми порами: E = E_s φ² (стенки-балки изгибаются)."""
    return E_s * np.asarray(phi, float) ** 2


def gas_stress(eps, phi, p0=atm):
    """Вклад воздуха в закрытых порах при сжатии eps (изотермически, без бокового расширения)."""
    eps = np.asarray(eps, float)
    return p0 * eps / (1 - eps - phi)


def closed_modulus(phi, E_s, edge=0.8, p0=atm):
    """Модуль пены с закрытыми порами: рёбра (доля edge), стенки и газ."""
    phi = np.asarray(phi, float)
    return E_s * ((edge * phi) ** 2 + (1 - edge) * phi) + p0 / (1 - phi)


def foam_conductivity(phi, k_s=0.16, k_g=0.026):
    """Теплопроводность пены: воздушные поры в резине (Максвелл), без излучения."""
    x = 1 - np.asarray(phi, float)
    return k_s * (2 * k_s + k_g - 2 * x * (k_s - k_g)) / (2 * k_s + k_g + x * (k_s - k_g))


def dip_film(mu, U, rho, gamma=0.022):
    """Толщина жидкой плёнки на форме, вынимаемой со скоростью U (Ландау–Левич); верно при μU/γ ≪ 1."""
    return 0.944 * (mu * U) ** (2 / 3) / (gamma ** (1 / 6) * (rho * G0) ** 0.5)


def drain_film(mu, U, rho):
    """Верхняя оценка для вязкого клея: h = √(μU/ρg) — предел, когда поверхностное натяжение неважно."""
    return (mu * U / (rho * G0)) ** 0.5


def dry_thickness(h_wet, w, rho_glue, rho_solid):
    """Толщина сухого слоя; w — массовая доля сухого вещества."""
    return h_wet * w * rho_glue / rho_solid


def knife_film(gap):
    """Мокрый слой за плоским ножом: линейный профиль скорости даёт половину зазора."""
    return gap / 2


def dilution_air(solvent, M, lel, share=0.25, T=298.15, p=atm):
    """Расход воздуха, м³/с, чтобы пары (solvent, кг/с) составили share от нижнего предела lel (доля)."""
    return solvent / (M * 1e-3) * R * T / p / (lel * share)


def spark_energy(C, U):
    """Энергия искры, Дж."""
    return 0.5 * C * np.asarray(U, float) ** 2


def balloon_radius_ratio(rho_ratio):
    """Во сколько раз растёт радиус мягкого шара, если плотность воздуха упала в rho_ratio раз."""
    return np.asarray(rho_ratio, float) ** (1 / 3)


def net_lift(d, m_shell, gas=0.0838, air=1.204):
    """Подъёмная сила за вычетом оболочки, кг (водород при 20 °C)."""
    return np.pi / 6 * d**3 * (air - gas) - m_shell
