"""Усталость эластомеров: рост трещины за цикл и число циклов до разрушения.

Скорость роста трещины за один цикл «0 → максимум → 0» зависит от наибольшей
энергии раздира цикла T, Дж/м²:
  T ≤ T₀        dc/dN = r                 (механического роста нет),
  T₀ < T < T_t  dc/dN = r + A(T − T₀)     (припороговый участок),
  T ≥ T_t       dc/dN = r + B·T^β         (степенной участок);
A выбирается из непрерывности при T = T_t. Длины — в м, dc/dN — в м/цикл.
Для полосы с краевым надрезом T = q·c, q = 2kU (см. `rti.fracture`).
"""
from __future__ import annotations

import numpy as np

from .fracture import static_lifetime


def growth_rate(T, B, beta, T0=0.0, Tt=None, r=0.0):
    """dc/dN, м/цикл. Без Tt степенной закон действует от самого порога T₀."""
    T = np.asarray(T, float)
    power = B * np.maximum(T, 1e-300) ** beta
    if Tt is not None:
        near = B * Tt**beta * (T - T0) / (Tt - T0)
        power = np.where(T < Tt, near, power)
    return r + np.where(T > T0, power, 0.0)


def cycles(c0, c1, q, law, n=4000):
    """Число циклов роста трещины от c0 до c1 при T = q·c; law(T) → dc/dN.
    Интеграл ∫dc/(dc/dN) по логарифмической сетке; inf, если трещина стоит."""
    c = np.geomspace(c0, c1, n)
    rate = law(q * c)
    if np.any(rate <= 0):
        return np.inf
    return float(np.trapezoid(c / rate, np.log(c)))


def power_cycles(c0, q, B, beta, c1=np.inf):
    """То же для чистого степенного закона: формула в замкнутом виде."""
    return static_lifetime(c0, q, B, beta, c1)


def flaw_from_life(N, q, B, beta, c1=np.inf):
    """Начальный дефект, при котором срок степенного закона равен N."""
    p = beta - 1
    end = 0.0 if np.isinf(c1) else c1 ** (-p)
    return (N * p * B * q**beta + end) ** (-1 / p)


def grow(c0, blocks, law, c1, max_repeats=10**6):
    """Рост трещины при повторяющейся программе blocks = [(q, n), …].

    Возвращает число полных и частичных повторений программы до c1
    (np.inf, если за программу трещина не выросла)."""
    c, total = c0, 0.0
    size = sum(n for _, n in blocks)
    for _ in range(max_repeats):
        start = c
        for q, n in blocks:
            left = float(n)
            while left > 0:
                rate = float(law(q * c))
                if rate <= 0:
                    total += left
                    break
                step = min(left, 0.002 * c / rate)       # прирост не больше 0,2 % за шаг
                mid = float(law(q * (c + rate * step / 2)))
                c += mid * step
                total += step
                left -= step
                if c >= c1:
                    return total / size
        if c == start:
            return np.inf
    return np.inf


def miner_life(c0, blocks, law, c1):
    """Число повторений программы по правилу Пальмгрена–Майнера: 1/Σ(n/N)."""
    damage = sum(n / cycles(c0, c1, q, law) for q, n in blocks)
    return np.inf if damage == 0 else 1 / damage
