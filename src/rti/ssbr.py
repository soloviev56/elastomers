"""Растворные бутадиен-стирольные каучуки: температура стеклования по составу,
блочность стирола, поверхностная плотность функциональных концов цепей.

S — массовая доля стирола в каучуке; V — доля звеньев 1,2 в бутадиеновой части.
Температуры стеклования — °C.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import N_A

from .polymerization import composition_drift, sequence_probabilities
from .structure import unit_fraction_in_runs_at_least

# Куперман, 2011, ур. (2.2): 1/Tg = A − B·S − C·V·(1 − S), Tg — K
FOX_A, FOX_B, FOX_C = 0.00578, 0.0031, 0.00212
KELVIN = 273.0                                    # как в исходной формуле


def tg_linear(S, V):
    """Линейная формула (Куперман, 2011, ур. (2.1))."""
    return 150.5 * np.asarray(S, dtype=float) + 105.5 * np.asarray(V, dtype=float) - 104


def tg_fox(S, V, A=FOX_A, B=FOX_B, C=FOX_C):
    """Уравнение Фокса для звеньев 1,4, 1,2 и стирола."""
    S, V = np.asarray(S, dtype=float), np.asarray(V, dtype=float)
    return 1 / (A - B * S - C * V * (1 - S)) - KELVIN


def vinyl_for_tg(tg, S, A=FOX_A, B=FOX_B, C=FOX_C):
    """Доля звеньев 1,2 в бутадиеновой части, при которой tg_fox = tg."""
    S = np.asarray(S, dtype=float)
    return (A - B * S - 1 / (tg + KELVIN)) / (C * (1 - S))


def vinyl_in_polymer(S, V):
    """Массовая доля звеньев 1,2 во всём каучуке."""
    return np.asarray(V, dtype=float) * (1 - np.asarray(S, dtype=float))


def blocky_styrene(fB0, rB, rS, L, x_max=0.995, n=2000):
    """Доля звеньев стирола в последовательностях не короче L при периодической
    сополимеризации (мольная доля бутадиена в загрузке fB0) до конверсии x_max.
    Статистика последовательностей считается по местному составу смеси, что верно,
    пока блок намного короче участка цепи, на котором состав заметно меняется."""
    X = np.linspace(0, x_max, n)
    f1, F1, _ = composition_drift(fB0, rB, rS, X)
    _, pSS = sequence_probabilities(f1, rB, rS)
    share = unit_fraction_in_runs_at_least(L, pSS)
    return float(np.trapezoid((1 - F1) * share, X) / np.trapezoid(1 - F1, X))


def groups_per_nm2(phr_polymer, Mn, groups, phr_filler, surface):
    """Число функциональных групп каучука на 1 нм² поверхности наполнителя.
    Mn — г/моль; groups — групп на цепь; surface — м²/г."""
    return phr_polymer / Mn * groups * N_A / (phr_filler * surface * 1e18)
