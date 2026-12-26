"""Течение наполненных резиновых смесей: предел текучести, тиксотропия,
пластометр сжатия. СИ: Па, м, с, Н.

Уравнение Скотта–Гершеля–Балкли: τ = Y + K·γ̇ⁿ.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

from .viscometry import MOONEY_NM, ROTOR, ROTOR_T, mooney_units

G_ACC = 9.80665


def stress(rate, Y, K, n):
    return Y + K * np.asarray(rate, dtype=float) ** n


def apparent_index(rate, Y, K, n):
    """Наклон dlnτ/dlnγ̇: то, что измерит прибор, если предела текучести «не заметить»."""
    flow = K * np.asarray(rate, dtype=float) ** n
    return n * flow / (Y + flow)


def mooney_with_yield(Y, K, n):
    """Вязкость по Муни смеси с пределом текучести (вклады Y и K складываются)."""
    R = ROTOR["L"] / 2
    return Y * (4 * np.pi * R**3 / 3 + 2 * np.pi * R**2 * ROTOR_T) / MOONEY_NM + mooney_units(K, n)


def sag_height(Y, rho):
    """Высота столба, при которой сдвиговое напряжение ρgh/2 от веса достигает Y."""
    return 2 * Y / (rho * G_ACC)


def creep_rate(eta0, rho, h):
    """Скорость растяжения ньютоновского столба под своим весом у подвеса: ρgh/(3η₀)."""
    return rho * G_ACC * h / (3 * eta0)


def defo_force(K, n, h0=0.010, h1=0.004, D=0.010, time=30.0):
    """Нагрузка (Н), сжимающая цилиндр от h0 до h1 за время time (прибор Дефо).

    Однородное сжатие без трения о плиты: σ = 3^((n+1)/2)·K·ε̇ⁿ, A·h = const.
    """
    A0 = np.pi * D**2 / 4
    integral = quad(lambda h: (A0 * h0 / h) ** (1 / n) / h, h1, h0)[0]
    return 3 ** ((n + 1) / 2) * K * (integral / time) ** n


def squeeze_force(K, n, R, h, speed):
    """Сила сближения двух дисков, зазор h ≪ R (уравнение Скотта)."""
    return 2 * np.pi * K * ((2 * n + 1) / n * speed) ** n * R ** (n + 3) / ((n + 3) * h ** (2 * n + 1))


def startup(t, rate, Y, K, n, G, extra=0.0, gamma_c=5.0):
    """Напряжение после пуска течения со скоростью rate: вязкоупругая часть
    (одно время релаксации) + структура. extra — добавочная прочность структуры,
    накопленная за отдых (в долях Y); разрушается как exp(−γ/γ_c)."""
    t = np.asarray(t, dtype=float)
    visc = K * rate**n
    out = visc * (1 - np.exp(-G * rate * t / visc))
    g = rate * t
    return out + Y * (1 + extra * np.exp(-g / gamma_c)) * (1 - np.exp(-G * g / Y))


def loss_tangent_from_slope(alpha):
    """tg δ материала, у которого напряжение спадает как t^(−α)."""
    return np.tan(np.pi * np.asarray(alpha, dtype=float) / 2)
