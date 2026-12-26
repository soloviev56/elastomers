"""Обработка данных реометрии: капилляр (Бэгли, Рабинович, Муни), щель,
диск–диск, вискозиметр Муни.

Все величины в СИ: Па, м, с, м³/с. Жидкость при расчётах «вперёд» —
степенная, τ = K·γ̇ⁿ.
"""
from __future__ import annotations

import numpy as np

MOONEY_NM = 0.0830          # Н·м на единицу Муни
MOONEY_RPM = 2.0
# ISO 289-1, табл. 1: диаметры большого и малого ротора, толщина ротора,
# диаметр и глубина камеры, м
ROTOR = {"L": 38.10e-3, "S": 30.48e-3}
ROTOR_T, CAVITY_D, CAVITY_H = 5.54e-3, 50.9e-3, 10.59e-3


# --- капилляр и щель -------------------------------------------------------

def apparent_rate(Q, R):
    """Кажущаяся скорость сдвига в капилляре 4Q/(πR³)."""
    return 4 * Q / (np.pi * np.asarray(R, dtype=float) ** 3)


def bagley(L_D, p):
    """Прямая Бэгли p = 4τ_w(L/D + e): возвращает (τ_w, e)."""
    slope, p0 = np.polyfit(L_D, p, 1)
    return slope / 4, p0 / slope


def rabinowitsch(rate_app, tau_w, slit=False):
    """Истинная скорость сдвига на стенке. n' = dlnτ/dlnγ̇_a находится по
    точкам. Капилляр: (3n'+1)/(4n'), щель: (2n'+1)/(3n'). Возвращает (γ̇_w, n')."""
    n = np.gradient(np.log(tau_w), np.log(rate_app))
    k = (2 * n + 1) / (3 * n) if slit else (3 * n + 1) / (4 * n)
    return np.asarray(rate_app) * k, n


def slip(R, rate_app):
    """Метод Муни при одном τ_w: γ̇_a = γ̇_0 + 4v_s/R. Возвращает (v_s, γ̇_0)."""
    slope, g0 = np.polyfit(1 / np.asarray(R, dtype=float), rate_app, 1)
    return slope / 4, g0


def capillary_rate(tau_w, R, K, n, v_slip=0.0):
    """Кажущаяся скорость сдвига степенной жидкости при данном τ_w, со скольжением."""
    return 4 * n / (3 * n + 1) * (tau_w / K) ** (1 / n) + 4 * v_slip / R


# --- диски -----------------------------------------------------------------

def disc_rim_stress(M, R, S):
    """Напряжение на краю диска (одна сторона): (3+S)M/(2πR³), S = dlnM/dlnΩ."""
    return (3 + S) * M / (2 * np.pi * R**3)


def mooney_torque(K, n, rotor="L", rpm=MOONEY_RPM):
    """Момент на роторе Муни, Н·м: (две плоские стороны, боковая кромка).

    Плоские стороны — течение диск–диск в зазоре h; кромка — течение
    Куэтта между ротором и стенкой камеры. Взаимное влияние не учтено.
    """
    R, Rc = ROTOR[rotor] / 2, CAVITY_D / 2
    h, om = (CAVITY_H - ROTOR_T) / 2, 2 * np.pi * rpm / 60
    faces = 4 * np.pi * R**3 * K * (om * R / h) ** n / (3 + n)
    couette = 2 * om / (n * (R ** (-2 / n) - Rc ** (-2 / n)))
    return faces, 2 * np.pi * ROTOR_T * K * couette**n


def mooney_units(K, n, rotor="L", rpm=MOONEY_RPM):
    """Ожидаемая вязкость по Муни степенной жидкости, ед."""
    return sum(mooney_torque(K, n, rotor, rpm)) / MOONEY_NM


def mooney_rim_rate(rotor="L", rpm=MOONEY_RPM):
    """Скорость сдвига на краю плоской стороны ротора, 1/с."""
    return 2 * np.pi * rpm / 60 * ROTOR[rotor] / (CAVITY_H - ROTOR_T)


def consistency_from_mooney(units, n, rotor="L"):
    """K (Па·сⁿ) по вязкости Муни при известном индексе течения."""
    return units / mooney_units(1.0, n, rotor)
