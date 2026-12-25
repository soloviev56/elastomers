"""Силанизация кремнезёма: стехиометрия и кинетика двух последовательных реакций.

Первичная реакция (k_a): молекула силана садится на поверхность и отдаёт n1 моль этанола.
Вторичная (k_b): соседние привитые молекулы сшиваются между собой и отдают ещё n2 моль.
Обе — первого порядка. Время — минуты, температура — °C, энергия активации — Дж/моль.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import N_A, R


def surface_density(phr, M, phr_filler, surface):
    """Молекул силана на 1 нм² наполнителя; M — г/моль, surface — м²/г."""
    return phr / M * N_A / (phr_filler * surface * 1e18)


def dose(density, M, phr_filler, surface):
    """Доза силана, м.ч., для заданного числа молекул на 1 нм²."""
    return density * M * phr_filler * surface * 1e18 / N_A


def rate(T, k_ref, E, T_ref):
    """Константа скорости при T (°C) по значению k_ref при T_ref."""
    return k_ref * np.exp(-E / R * (1 / (np.asarray(T, float) + 273.15) - 1 / (T_ref + 273.15)))


def conversion(t, k):
    """Степень первичной реакции при постоянной температуре."""
    return 1 - np.exp(-k * np.asarray(t, float))


def hold_time(x, k):
    """Время достижения степени x при постоянной температуре."""
    return -np.log1p(-x) / k


def history_conversion(t, T, k_ref, E, T_ref):
    """Степень первичной реакции по ходу режима T(t) (трапеции по узлам)."""
    t, k = np.asarray(t, float), rate(T, k_ref, E, T_ref)
    dose_ = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(t))])
    return 1 - np.exp(-dose_)


def ethanol(t, ka, kb, n1=2.0, n2=2.0):
    """Этанол, моль на моль силана, для цепочки A → B → C (n1 на первой стадии, n2 на второй)."""
    t = np.asarray(t, float)
    a = np.exp(-ka * t)
    b = ka / (ka - kb) * (np.exp(-kb * t) - a)
    return n1 * (1 - a) + n2 * (1 - a - b)
