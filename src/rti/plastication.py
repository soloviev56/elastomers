"""Пластикация каучука: вязкость по Муни и молекулярная масса, разогрев и
кинетика деструкции при обработке с перерывами на охлаждение.

Масса дана отношением x = M₀/M_n (x − 1 — число разрывов на исходную цепь).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .mechano import overall_rate, shift_nr


def chain_cuts(ML0, ML, b=2.0):
    """Разрывов на исходную цепь по вязкости Муни, если ML ∝ M^b."""
    return (np.asarray(ML0, float) / np.asarray(ML, float)) ** (1 / b) - 1


def mooney(ML0, x, b=2.0):
    """Вязкость по Муни после уменьшения массы в x раз."""
    return ML0 * np.asarray(x, float) ** (-b)


def adiabatic_rise(kwh_per_kg, cp=1900.0, kept=1.0):
    """Подъём температуры, К, если в каучуке остаётся доля kept энергии (кВт·ч/кг)."""
    return kept * kwh_per_kg * 3.6e6 / cp


def carrer(h0, h1, h2):
    """Пластичность P, мягкость S и доля необратимой деформации R (P = S·R) по трём
    высотам образца: исходной, под грузом и после отдыха."""
    return (h0 - h2) / (h0 + h1), (h0 - h1) / (h0 + h1), (h0 - h2) / (h0 - h1)


def masticate(minutes, T_wall=323.0, T_start=None, x0=1.0, power=1500.0, cool=10.0,
              k=0.03, x_lim=6.0, n=0.35, soft=1.2, cp=1900.0, points=200):
    """Один проход: температура (К) и x(t).

    power — мощность на 1 кг холодного непластицированного каучука, Вт/кг; падает как
    a_T^n с нагревом и как x^(−soft) с размягчением. cool — теплоотдача, Вт/(кг·К).
    k — скорость механической деструкции при 25 °C, 1/мин; предел x_lim = M₀/M_∞.
    Возвращает (t, T, x), t — мин."""
    base = shift_nr(T_wall) ** n

    def rhs(_, y):
        T, x = y
        mech, ox = overall_rate(T, n=n)
        heat = power * shift_nr(T) ** n / base * x ** (-soft)
        return [60 * (heat - cool * (T - T_wall)) / cp, k * (mech * max(x_lim - x, 0) + ox * x_lim)]

    t = np.linspace(0, minutes, points)
    s = solve_ivp(rhs, (0, minutes), [T_wall if T_start is None else T_start, x0],
                  t_eval=t, rtol=1e-8, atol=1e-8)
    return s.t, s.y[0], s.y[1]


def passes(times, **kw):
    """Несколько проходов с полным охлаждением между ними: список (t, T, x)."""
    out, x = [], kw.pop("x0", 1.0)
    for m in times:
        r = masticate(m, x0=x, **kw)
        out.append(r); x = float(r[2][-1])
    return out
