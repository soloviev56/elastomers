"""Подвулканизация: расход запаса времени по записи температуры, поправка на
прогрев образца в вискозиметре, накопление при возврате смеси.

Температуры — °C, энергия активации — Дж/моль; времена в одних единицах.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .cureheat import equivalent_time, shift
from .rheometry import sample_temperature


def life_used(t, T_c, ts_ref, T_ref_c, E):
    """Израсходованная доля запаса D(t) = ∫dt/t_s(T) по непрерывной записи T(t)."""
    return equivalent_time(t, T_c, T_ref_c, E) / ts_ref


def isothermal_scorch(t_measured, T_die, T0, tau, E, n=4000):
    """Время до подвулканизации при постоянной T_die, если прибор показал t_measured,
    а образец прогревался от T0 с постоянной времени tau (правило аддитивности)."""
    t = np.linspace(0, t_measured, n)
    return float(equivalent_time(t, sample_temperature(t, T_die, T0, tau), T_die, E)[-1])


def scorch_energy(t1, T1, t2, T2, T0, tau):
    """Энергия активации по двум временам, измеренным с прогревом образца."""
    def miss(E):
        a, b = (isothermal_scorch(t, T, T0, tau, E) for t, T in ((t1, T1), (t2, T2)))
        return np.log(a / b) - np.log(shift(T2, T1, E))
    return float(brentq(miss, 2e4, 4e5))


def passes_to_scorch(D0, d):
    """Наименьшее число проходов n, при котором D0 + n·d ≥ 1."""
    return int(np.ceil((1 - D0) / d - 1e-9))


def scorched_fraction(r, D0, d):
    """Доля выхода, прошедшая машину не меньше passes_to_scorch раз, если доля r
    выхода каждый раз возвращается: P(n ≥ N) = r^(N−1)."""
    return np.asarray(r, dtype=float) ** (passes_to_scorch(D0, d) - 1)
