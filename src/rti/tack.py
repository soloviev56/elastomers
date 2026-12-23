"""Клейкость и автогезия: установление контакта, заживление границы рептацией.

Все величины — в СИ.
"""

import numpy as np


def full_contact_pressure(E, slope, nu=0.5):
    """Давление, сминающее синусоидальную шероховатость до полного контакта: πE*·h/λ.

    slope = h/λ — отношение амплитуды к длине волны (Джонсон, 1985)."""
    return np.pi * E / (1 - nu**2) * slope


def contact_time(eta, P, slope):
    """Время полного контакта вязкой поверхности: в формуле выше E* = 4G заменено на 4η/t."""
    return 4 * np.pi * eta * slope / P


def reptation_time(eta0, G_N):
    """Время рептации из вязкости и модуля плато (Дои — Эдвардс): η₀ = (π²/12)G_N·τ."""
    return 12 * eta0 / (np.pi**2 * G_N)


def minor_chain(t, D):
    """Средняя длина хвоста цепи, вышедшего из старой трубки: 2√(Dt/π); D — вдоль трубки."""
    return 2 * np.sqrt(D * np.asarray(t, dtype=float) / np.pi)


def penetration(t, D, a):
    """Глубина проникания хвоста через границу: √(aℓ/3), a — шаг трубки."""
    return np.sqrt(a * minor_chain(t, D) / 3)


def simulate_penetration(times, D, a, n_chains, rng, substeps=60):
    """Та же глубина прямым моделированием: блуждание вдоль трубки и случайный ход хвоста."""
    out = []
    for t in times:
        s = np.cumsum(rng.normal(0, np.sqrt(2 * D * t / substeps), (n_chains, substeps)), axis=1)
        tail = np.maximum(s.max(axis=1), 0)
        out.append(np.sqrt(np.mean(rng.normal(0, np.sqrt(a * tail / 3))**2)))
    return np.array(out)


def healing(t, tau, n=0.25):
    """Доля прочности целого материала: (t/τ)ⁿ до τ, затем 1."""
    return np.minimum(1.0, (np.asarray(t, dtype=float) / tau)**n)


def time_exponent(t, F):
    """Показатель n в F ~ tⁿ по методу наименьших квадратов в логарифмах."""
    return float(np.polyfit(np.log(t), np.log(F), 1)[0])


def arrhenius_factor(E, T1, T2):
    """Во сколько раз ускоряется процесс с энергией активации E при нагреве T1 → T2 (K)."""
    return np.exp(E / 8.314462618 * (1 / T1 - 1 / T2))
