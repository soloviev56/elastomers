"""Порообразователи: выход газа, расширение, давление в форме, рост пор в сшивающейся резине.

Количество газа g — см³ (0 °C, 1 атм) на 1 см³ резины без пор. Степень пористости x — объём
пор на единицу объёма резины; пористость x/(1+x), степень расширения 1+x. Температуры — °C.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import R
from scipy.optimize import brentq

V0 = 22414.0          # см³/моль при 0 °C и 1 атм
ATM = 101325.0
_s, _w = np.polynomial.legendre.leggauss(48)
_s, _w = 0.5 * (_s + 1), 0.5 * _w
_M, _dM = _s**3, 3 * _s**2 * _w


def gas_yield(M, moles):
    """Газовое число, см³/г: moles молей газа из моля вещества."""
    return moles * V0 / M


def gas_per_volume(dose, number, mass, rho):
    """Газ на 1 см³ резины: доза и масса смеси — масс. ч., number — см³/г, rho — г/см³."""
    return dose * number * rho / mass


def free_ratio(g, T=25.0, S=0.0, P=1.0):
    """Объём пор без сопротивления стенок: x = g·T/273/P − S (S — растворимость, см³/см³/атм)."""
    return np.maximum(g * (T + 273.15) / 273.15 / P - S * (T + 273.15) / 273.15, 0.0)


def mould_pressure(g, x, T, S=0.0):
    """Давление газа (атм), если порам в форме оставлен объём x: g = P·(x·273/T + S)."""
    return g / (x * 273.15 / (T + 273.15) + S)


def shell(x, x0=0.0):
    """Давление на единицу модуля G, нужное, чтобы раздуть пору от x0 до x (неогуковский слой)."""
    lam = ((_M + x) / (_M + x0)) ** (1 / 3)
    return float(np.sum(2 * (lam**2 - lam**-4) / (3 * (_M + x)) * _dM))


def expand(g, G, T=25.0, S=0.0):
    """Равновесный объём пор резины с модулем G (Па), сшитой до вспенивания, при внешней 1 атм."""
    f = lambda x: mould_pressure(g, x, T, S) - 1 - G / ATM * (2 / (1 + x)**(1 / 3) + 0.5 / (1 + x)**(4 / 3))
    hi = float(free_ratio(g, T, S)) + 1e-9
    return 0.0 if f(1e-9) <= 0 else brentq(f, 1e-9, hi)


def kissinger(beta, Tp):
    """E (Дж/моль) и A (1/с) реакции первого порядка по пикам: beta — К/мин, Tp — °C."""
    b, T = np.asarray(beta, float) / 60, np.asarray(Tp, float) + 273.15
    k, c = np.polyfit(1 / T, np.log(b / T**2), 1)
    E = -k * R
    return E, np.exp(c) * E / R


def rate(E, A, T):
    """Константа скорости первого порядка, 1/с."""
    return A * np.exp(-E / R / (np.asarray(T, float) + 273.15))


def cure(t, ts, t90):
    """Степень вулканизации: ноль до ts, затем первый порядок с α(t90) = 0,9."""
    return 1 - np.exp(-np.log(10) * np.maximum(np.asarray(t, float) - ts, 0) / (t90 - ts))


def foam(g, k, ts, t90, G, T, S=0.0, t_end=None, n=160):
    """Свободное вспенивание при постоянной температуре: газ выделяется со скоростью k.

    Каждая порция сетки возникает ненапряжённой при той степени расширения, какая есть
    в этот момент. Газ не теряется, вязкость смеси не учитывается. Возвращает t, α, долю газа β, x.
    """
    t_end = t_end or max(ts + 2.5 * (t90 - ts), 5 / k)
    t = np.linspace(0, t_end, n)
    a, b = cure(t, ts, t90), 1 - np.exp(-k * t)
    x = np.zeros(n)
    steps = [(a[0], 0.0)] if a[0] > 0 else []     # сетка, готовая до начала выделения газа
    for i in range(1, n):
        q = g * b[i]
        hi = float(free_ratio(q, T, S))
        press = lambda z: sum(d * shell(z, z0) for d, z0 in steps) * G / ATM
        f = lambda z: mould_pressure(q, z, T, S) - 1 - press(z)
        if hi <= 1e-6 or f(1e-6) <= 0:
            x[i] = 0.0
        else:
            x[i] = brentq(f, 1e-6, hi + 1e-6)
        if a[i] > a[i - 1]:
            steps.append((a[i] - a[i - 1], x[i]))
    return {"t": t, "cure": a, "gas": b, "x": x}
