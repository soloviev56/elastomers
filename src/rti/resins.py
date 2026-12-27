"""Смолы в резиновых смесях: клеящие, усиливающие (новолак + донор метилена), вулканизующие.

Всё в расчёте на 100 масс. ч. каучука, если не сказано иное; количества вещества — ммоль на 100 г каучука.
"""
from __future__ import annotations

import numpy as np

M_PHENOL = 94.11
M_BRIDGE = 12.01          # прирост массы на мостик: CH2 вместо двух H
M_HMTA = 140.19           # (CH2)6N4
M_HMMM = 390.44           # C3N6(CH2OCH3)6
M_NH3 = 17.03
M_CH2OH = 31.03
M_IB = 56.11              # звено изобутилена


def fox(w, Tg):
    """Температура стеклования однородной смеси по Фоксу, К: 1/Tg = Σ wᵢ/Tgᵢ."""
    w, Tg = np.asarray(w, float), np.asarray(Tg, float)
    return w.sum(-1) / (w / Tg).sum(-1)


def novolac(n):
    """Цепочка из n фенольных колец: молярная масса и число свободных активных положений."""
    return n * M_PHENOL + (n - 1) * M_BRIDGE, 3 * n - 2 * (n - 1)


def donor_full(n, donor="HMTA"):
    """Доза донора на единицу массы новолака, при которой заняты все положения.

    ГМТА отдаёт 6 групп CH2, каждая связывает два кольца. ГМММ — шестифункциональный
    узел: каждая ветвь занимает одно положение.
    """
    M, f = novolac(n)
    return f / 12 * M_HMTA / M if donor == "HMTA" else f / 6 * M_HMMM / M


def donor_gel(n, donor="HMTA"):
    """Наименьшая доза для гелеобразования (Флори — Стокмайер, донор прореагировал полностью).

    Условие r·(f − 1)(g − 1) = 1: f — положений у новолака, g — ветвей у донора,
    r — доля занятых положений.
    """
    _, f = novolac(n)
    g = 2 if donor == "HMTA" else 6
    return donor_full(n, donor) / ((f - 1) * (g - 1))


def gel_fraction(dose, n, donor="HMTA"):
    """Массовая доля новолака, вошедшая в сетку, при дозе донора dose (на единицу массы смолы).

    u — вероятность, что ветвь через положение конечна: u = 1 − r + r·u^((f−1)(g−1)).
    Излишек донора сверх полного замещения не учитывается (r ≤ 1).
    """
    f = novolac(n)[1]
    g = 2 if donor == "HMTA" else 6
    r = np.minimum(np.asarray(dose, float) / donor_full(n, donor), 1.0)
    u = np.zeros_like(r)
    for _ in range(5000):
        u = 1 - r + r * u ** ((f - 1) * (g - 1))
    return 1 - u**f


def ammonia(dose):
    """Наибольшая масса аммиака из дозы ГМТА: 4 NH3 на молекулу."""
    return dose * 4 * M_NH3 / M_HMTA


def methylol(dose, percent):
    """Метилольные группы, ммоль на 100 г каучука; percent — масс. % CH2OH в смоле."""
    return dose * percent / 100 / M_CH2OH * 1e3


def double_bonds(mol_percent, M0=M_IB):
    """Двойные связи каучука, ммоль на 100 г; M0 — средняя масса звена."""
    return mol_percent / 100 / M0 * 1e5


def equivalent_filler(ratio, slope):
    """Сколько частей техуглерода дали бы то же отношение модулей: ln(ratio)/slope."""
    return np.log(ratio) / slope


def guth_gold_fraction(ratio):
    """Доля жёстких включений, при которой 1 + 2,5φ + 14,1φ² равно ratio."""
    return (-2.5 + np.sqrt(2.5**2 + 4 * 14.1 * (np.asarray(ratio) - 1))) / (2 * 14.1)
