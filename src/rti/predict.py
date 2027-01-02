"""Перенос лабораторных данных на изделие: импульсные режимы, сравнительные испытания, экстраполяция.

Статья: products/calculation/mechanical-behavior-prediction.qmd.
"""

import numpy as np


def pulse_harmonics(duty, n_max=2000, N=2**14):
    """Амплитуды гармоник c_n (n = 0…n_max) импульса sin(πθ/duty), 0 ≤ θ ≤ duty ≤ 1, остаток периода — покой.
    Размах импульса 1; c_0 — среднее значение."""
    th = np.arange(N) / N
    y = np.where(th < duty, np.sin(np.pi * th / duty), 0.0)
    c = 2 * np.abs(np.fft.rfft(y)) / N
    c[0] /= 2
    return c[:n_max + 1]


def pulse_loss(duty, loss_ratio=lambda n: 1.0 + 0 * n):
    """Потери за импульс в долях потерь за цикл синусоиды с тем же размахом и частотой повторения.
    loss_ratio(n) = E″(nω)/E″(ω); линейная вязкоупругость."""
    c = pulse_harmonics(duty)[1:]
    n = np.arange(1, len(c) + 1)
    return float(np.sum(n * loss_ratio(n) * c**2) / 0.25)


def fatigue_life(stress, strength, beta):
    """Степенной закон N = (σ_z/σ₀)^β."""
    return (strength / np.asarray(stress, float))**beta


def crossover(z1, b1, z2, b2):
    """Амплитуда, при которой сроки двух резин равны."""
    return float(np.exp((b1 * np.log(z1) - b2 * np.log(z2)) / (b1 - b2)))


def transfer_ratio(ratio_lab, severity, b1, b2):
    """N₁/N₂ в эксплуатации по N₁/N₂ в лаборатории; severity = σ_лаб/σ_экспл."""
    return ratio_lab * severity**(b1 - b2)


def extrapolation_factor(x1, x2, x):
    """Во сколько раз ст. отклонение прогноза по прямой через две точки больше, чем у одной точки."""
    k = (x - x2) / (x2 - x1)
    return float(np.hypot(1 + k, k))
