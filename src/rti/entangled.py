"""Сетки с топологическими ограничениями: стеснённые узлы (Флори–Эрман),
трубочные модели и слип-линк.

Каждая модель задана плотностью свободной энергии W(λ₁, λ₂, λ₃) несжимаемой
сетки. Вклад пропорционален модулю, поэтому W и напряжения — в единицах
переданных модулей. Напряжения условные (на исходное сечение), виды
испытаний — как в rti.hyperelastic (UT, ET, PS).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from .hyperelastic import stretches

ETA_BALL = 0.2343      # параметр подвижности слип-линка (Ball и др., 1981)


def nominal_stress(energy, lam, mode: str, h: float = 1e-5):
    """Условное напряжение dW/dλ (для ET — половина: тянут два направления);
    energy(l1, l2, l3) — скалярная функция или функция массивов."""
    lam = np.asarray(lam, dtype=float)
    up, dn = (energy(*stretches(lam + s, mode)) for s in (h, -h))
    return (up - dn) / (2 * h) / (2.0 if mode == "ET" else 1.0)


def reduced(energy, lam, mode: str = "UT"):
    """Напряжение, делённое на неогуковскую зависимость того же вида
    испытания; для UT — приведённое напряжение [f*] = σ/(λ − λ⁻²)."""
    lam = np.asarray(lam, dtype=float)
    power = {"UT": 2.0, "ET": 5.0, "PS": 3.0}[mode]
    return nominal_stress(energy, lam, mode) / (lam - lam**-power)


def phantom(G):
    """Гауссова сетка: W = (G/2)(Σλ² − 3)."""
    return lambda *l: 0.5 * G * (sum(x**2 for x in l) - 3.0)


def constrained_junctions(G_ph, kappa, f=4):
    """Флори (1977), Флори и Эрман (1982). G_ph — модуль фантомной сетки,
    κ — сила стеснения, μ/ξ = 2/(f − 2) — отношение числа узлов к
    циклическому рангу."""
    ratio = 2.0 / (f - 2.0)

    def energy(*l):
        s = 0.0
        for x in l:
            x2 = np.asarray(x, dtype=float) ** 2
            B = kappa**2 * (x2 - 1.0) / (x2 + kappa) ** 2
            D = x2 * B / kappa
            s = s + B + D - np.log1p(B) - np.log1p(D)
        return phantom(G_ph)(*l) + 0.5 * G_ph * ratio * s
    return energy


def constrained_modulus(G_ph, kappa, f=4):
    """Модуль сдвига при малых деформациях: от G_ph (κ = 0) до аффинного
    G_ph·f/(f − 2) при κ → ∞."""
    return G_ph * (1.0 + 2.0 / (f - 2.0) * kappa**2 * (kappa**2 + 1.0) / (1.0 + kappa) ** 4)


def nonaffine_tube(G_e):
    """Неаффинная трубка a ~ λ^½ (Рубинштейн и Панюков, 1997):
    W = G_e·Σ(λ + 1/λ − 2); приведённое напряжение G_e/(λ − λ^½ + 1)."""
    return lambda *l: G_e * sum(x + 1.0 / x - 2.0 for x in l)


def extended_tube(G_e, beta=1.0):
    """Трубочный член Хейнриха–Калиске: W = (2G_e/β²)Σ(λ^(−β) − 1)."""
    return lambda *l: 2.0 * G_e / beta**2 * sum(x**-beta - 1.0 for x in l)


def slip_links(G_s, eta=ETA_BALL):
    """Слип-линки (Ball, Doi, Edwards, Warner, 1981). Нормировано так,
    что вклад в модуль сдвига при малых деформациях равен G_s."""
    def energy(*l):
        s = 0.0
        for x in l:
            x2 = np.asarray(x, dtype=float) ** 2
            s = s + (1 + eta) * x2 / (1 + eta * x2) + np.log1p(eta * x2)
        return 0.5 * s
    g1 = reduced(energy, 1.0005)
    zero = energy(1.0, 1.0, 1.0)
    return lambda *l: G_s / g1 * (energy(*l) - zero)


def slip_tube_reduced(lam, G_e=1.0):
    """Приведённое напряжение модели слип-трубки при одноосной деформации
    (Рубинштейн и Панюков, 2002): цепь перетекает вдоль трубки, доли длины
    g_z + 2g_x = 3 минимизируют энергию. Нормировано на G_e при λ → 1."""
    def best(l):
        def dF(gz):
            gx = 0.5 * (3.0 - gz)
            d = lambda x, g: 0.5 * (-0.5 * x * g**-1.5 + 0.5 * g**-0.5 / x) - 1.0 / (3.0 * g)
            return d(l, gz) - d(l**-0.5, gx)
        return brentq(dF, 1e-6, 3 - 1e-6)

    def raw(l):
        gz = best(l)
        gx = 0.5 * (3.0 - gz)
        # частная производная по λ при постоянных g (они в минимуме)
        lx = l**-0.5
        s = 0.5 * ((gz**-0.5 - gz**0.5 / l**2) + 2 * (gx**-0.5 - gx**0.5 / lx**2) * (-0.5 * l**-1.5))
        return s / (l - l**-2)
    one = 0.5 * (raw(1.001) + raw(0.999))
    return G_e * np.array([raw(float(x)) for x in np.ravel(lam)]).reshape(np.shape(lam)) / one


def crossover(G_c, n):
    """Переход от незацепленной сетки к зацепленной (Панюков, 2020, ур. 60):
    G_c = νkT — аффинный модуль, n = N/N_e — число зацеплений на отрезок.
    Напряжения отсчитаны без перетекания вдоль трубки."""
    def energy(*l):
        s = 0.0
        for x in l:
            x = np.asarray(x, dtype=float)
            k = n / x
            s = s + 0.5 * (x**2 - 1.0) * k / np.tanh(k) + np.log(np.sinh(k) / k)
        return G_c * s
    return energy


def mooney_constants(lam, red):
    """Кажущиеся константы (2C₁, 2C₂) прямой [f*] = 2C₁ + 2C₂/λ."""
    c2, c1 = np.polyfit(1.0 / np.asarray(lam, dtype=float), red, 1)
    return c1, c2
