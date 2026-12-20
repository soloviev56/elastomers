"""Пероксидная вулканизация: кинетика распада пероксида и выход сшивок.

Распад пероксида — реакция первого порядка: [P] = [P]₀·2^(−t/t½),
t½ = ln 2 / k, k = A·exp(−E/(R·T)).

Температуры на входе — °C, время — в тех же единицах, что и t½,
E — Дж/моль, плотность — кг/м³.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import R, zero_Celsius


def _kelvin(temp_c):
    return np.asarray(temp_c, dtype=float) + zero_Celsius


def half_life(temp_c, E: float, lnA: float):
    """Период полураспада t½ = ln2 / (A·e^{−E/RT}); единицы времени — как у A⁻¹."""
    return np.log(2) / np.exp(lnA - E / (R * _kelvin(temp_c)))


def arrhenius_from_half_lives(T1_c: float, t1: float, T2_c: float, t2: float):
    """E и ln A по двум точкам «температура — период полураспада»
    (например, по паспортным температурам t½ = 10 ч и 1 ч)."""
    k1, k2 = np.log(2) / t1, np.log(2) / t2
    T1, T2 = _kelvin(T1_c), _kelvin(T2_c)
    E = R * np.log(k2 / k1) / (1 / T1 - 1 / T2)
    return float(E), float(np.log(k1) + E / (R * T1))


def temperature_for_half_life(t_half: float, E: float, lnA: float) -> float:
    """Температура (°C), при которой период полураспада равен t_half."""
    k = np.log(2) / t_half
    return float(E / (R * (lnA - np.log(k))) - zero_Celsius)


def decomposed_fraction(t, t_half):
    """Доля распавшегося пероксида за время t: 1 − 2^(−t/t½)."""
    return 1.0 - 0.5 ** (np.asarray(t, dtype=float) / t_half)


def half_lives_to(fraction: float) -> float:
    """Число периодов полураспада до распада доли `fraction`: −log₂(1 − x)."""
    return float(-np.log2(1.0 - fraction))


def crosslinks(phr: float, M: float, f: float) -> float:
    """Концентрация сшивок, моль на грамм каучука, при выходе f сшивок
    на молекулу распавшегося пероксида (весь пероксид распался)."""
    return phr / 100.0 / M * f


def chain_density(phr: float, M: float, f: float, rho: float) -> float:
    """Концентрация эластически активных цепей ν, моль/м³, тетрафункциональной
    сетки (две цепи на сшивку) при плотности каучука rho, кг/м³; концы цепей
    и физические узлы не учитываются."""
    return 2.0 * crosslinks(phr, M, f) * rho * 1e3
