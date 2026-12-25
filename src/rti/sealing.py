"""Сжатая резина уплотнений: остаточная деформация сжатия (ОДС), релаксация
напряжения, предельные значения. ОДС и напряжение — в долях единицы.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

R_GAS = 8.314462618
T0K = 273.15


def compression_set(h0, h1, h2):
    """ОДС по высотам: исходной h0, в сжатом состоянии h1, после отдыха h2."""
    return (h0 - h2) / (h0 - h1)


def set_error(h0, strain, dh):
    """Ошибка ОДС от ошибки dh в высоте h2 при степени сжатия strain."""
    return dh / (h0 * strain)


def physical_set(t_hold, t_rest, s):
    """Обратимая часть ОДС при логарифмической релаксации: s — доля напряжения,
    теряемая за декаду времени; t_hold — выдержка под сжатием, t_rest — отдых."""
    return s * np.log10(1 + np.asarray(t_hold, float) / t_rest)


def two_network_set(ratio, strain, phi=1.0):
    """ОДС двух гауссовых сеток: ratio = σ/σ0 исходной сетки, phi — доля
    разорванных цепей, восполненная новыми в сжатом состоянии."""
    lc, g1, g2 = 1 - strain, ratio, phi * (1 - ratio)
    if g2 == 0:
        return 0.0
    f = lambda l: g1 * (l**2 - 1 / l) + g2 * ((l / lc) ** 2 - lc / l)
    return (1 - brentq(f, lc * (1 - 1e-9), 1 + 1e-9)) / strain


def max_set(strain, opening):
    """Наибольшая ОДС, при которой кольцо ещё достаёт до раскрывшейся стенки;
    opening — раскрытие зазора (с усадкой резины) в долях исходного сечения."""
    return 1 - opening / strain


def stress_ratio(t, terms):
    """σ/σ0 как сумма экспонент; terms — пары (амплитуда, время)."""
    t = np.asarray(t, float)
    return sum(a * np.exp(-t / tau) for a, tau in terms)


def time_to_ratio(level, terms):
    """Время, за которое σ/σ0 падает до level."""
    hi = max(tau for _, tau in terms) * (1 + np.log(1 / level)) * 2
    return brentq(lambda t: stress_ratio(t, terms) - level, 0, hi)


def activation_energy(temp_c, times):
    """E, Дж/моль, по временам до одного и того же критерия (регрессия ln t — 1/T)."""
    x = 1 / (np.asarray(temp_c, float) + T0K)
    return float(np.polyfit(x, np.log(times), 1)[0] * R_GAS)


def shift(E, T_from, T_to):
    """Во сколько раз дольше идёт процесс при T_to, чем при T_from (°C)."""
    return float(np.exp(E / R_GAS * (1 / (T_to + T0K) - 1 / (T_from + T0K))))
