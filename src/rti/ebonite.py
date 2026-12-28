"""Эбонит и гуммирование: сера, теплота, напряжения в обкладке, вулканизация на месте.

Единицы СИ, температура в °C, доли — безразмерные.
Статья: technology/manufacturing/ebonite-coatings.qmd.
"""

import numpy as np
from scipy.constants import R

M_S = 32.06                 # г/моль
M_UNIT = {"изопрен": 68.12, "бутадиен": 54.09}


def full_sulfur(unit="изопрен", diene=1.0):
    """Сера, масс. ч. на 100 масс. ч. каучука, при одном атоме S на двойную связь.

    diene — массовая доля диеновых звеньев в каучуке.
    """
    return 100 * diene * M_S / M_UNIT[unit]


def shrinkage(phr, rho_rubber=920.0, rho_s=2070.0, rho_ebonite=1170.0, inert=0.0):
    """Объёмная усадка при вулканизации; inert — объёмная доля инертного наполнителя."""
    v0 = 100 / rho_rubber + phr / rho_s
    return (1 - inert) * (1 - (100 + phr) / rho_ebonite / v0)


def adiabatic_rise(heat, c=1376.0):
    """Разогрев без теплоотвода, К; heat — Дж/кг смеси."""
    return heat / c


def critical_thickness(q, T_c, E, k=0.163, one_sided=False):
    """Предельная толщина пластины по Франк-Каменецкому (δ = 0,88), м.

    q — тепловыделение, Вт/м³, при температуре поверхности T_c.
    one_sided — вторая сторона тепла не отводит.
    """
    beta = E / (R * (T_c + 273.15) ** 2)
    half = np.sqrt(0.878 * k / (beta * q))
    return half if one_sided else 2 * half


def lag_length(E, mu, h_hard, G, h_soft):
    """Длина передачи усилия через мягкий подслой: √(E h H/((1 − μ) G)), м."""
    return np.sqrt(E / (1 - mu) * h_hard * h_soft / G)


def mismatch_stress(x, L, lam, E, mu, d_alpha, dT):
    """Напряжение в плите обкладки шириной 2L на расстоянии x от середины, Па."""
    return E / (1 - mu) * d_alpha * dT * (1 - np.cosh(x / lam) / np.cosh(L / lam))


def edge_shear(L, lam, d_alpha, dT, h_soft):
    """Сдвиг подслоя у края плиты."""
    return d_alpha * dT * lam * np.tanh(L / lam) / h_soft


def wall_temperature(T_in, T_out, h_in, lining, k_lining, h_out, insulation=0.0, k_ins=0.05):
    """Температура металла за обкладкой (сопротивлением металла пренебрегаем), °C."""
    r_in = 1 / h_in + lining / k_lining
    r_out = 1 / h_out + insulation / k_ins
    return T_in - (T_in - T_out) * r_in / (r_in + r_out)


def through_defects(n1, n2, area, reach):
    """Среднее число сквозных дефектов у двух листов.

    n1, n2 — проколов на м²; reach — расстояние, на котором два прокола сообщаются, м.
    """
    return n1 * n2 * area * np.pi * reach**2


def air_breakdown(d):
    """Пробой воздуха в однородном поле при 20 °C и 101 кПа, В; d — зазор, м."""
    cm = 100 * np.asarray(d, float)
    return 1e3 * (24.22 * cm + 6.08 * np.sqrt(cm))
