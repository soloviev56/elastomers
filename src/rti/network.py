"""Структура серной сетки: химические зонды, баланс серы, созревание сшивок, ЯМР.

Концентрации сшивок — в любых одинаковых единицах; тройки идут в порядке
(моно-, ди-, полисульфидные).
"""

import numpy as np
from scipy.optimize import brentq


# --- Химические зонды ----------------------------------------------------------

def shares(nu0, nu_mild, nu_strong, ends=0.0):
    """Доли моно-, ди- и полисульфидных сшивок по трём плотностям цепей.

    nu0 — до обработки, nu_mild — после зонда на полисульфиды, nu_strong — после зонда
    на поли- и дисульфиды; ends = 2ρ/M — поправка на свободные концы (0 — без неё)."""
    total = nu0 + ends
    return (nu_strong + ends) / total, (nu_mild - nu_strong) / total, (nu0 - nu_mild) / total


# --- Баланс серы ---------------------------------------------------------------

def bridge_length(E, E_after):
    """Средняя длина мостика: E − E′ + 1; E′ измерен после трифенилфосфина."""
    return E - E_after + 1


def off_bridge(X, E_after):
    """Сера вне мостиков на грамм каучука: X·(E′ − 1)."""
    return X * (E_after - 1)


# --- Созревание: поли → ди → моно, часть полисульфидных рвётся --------------------

def fluxes(before, after):
    """Сколько полисульфидных сшивок укоротилось и сколько распалось.

    Баланс: ди теряют столько, сколько прибыло моно, и получают укоротившиеся поли."""
    b, a = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    return float(a[1] + a[0] - b[1] - b[0]), float(b.sum() - a.sum())


def mature(t, before, k_short, k_break, k_di):
    """Концентрации (моно, ди, поли) в моменты t при постоянных скоростях первого порядка."""
    m0, d0, p0 = before
    t = np.asarray(t, dtype=float)
    k = k_short + k_break
    p = p0 * np.exp(-k * t)
    gain = k_short * p0 * (np.exp(-k * t) - np.exp(-k_di * t)) / (k_di - k)
    d = d0 * np.exp(-k_di * t) + gain
    m = m0 + d0 + k_short / k * (p0 - p) - d
    return m, d, p


def fit_maturation(before, after, t):
    """Константы (укорочение, распад, ди → моно) по составу до и после времени t."""
    short, broken = fluxes(before, after)
    k = np.log(before[2] / after[2]) / t
    ks = k * short / (short + broken)
    kd = brentq(lambda x: mature(t, before, ks, k - ks, x)[1] - after[1], 1e-6 / t, 50.003 / t)
    return ks, k - ks, kd


# --- ЯМР -----------------------------------------------------------------------

def nmr_density(D_res, d_ref=617.0):
    """Концентрация «сшивок» 1/(2M_c), моль/г, по остаточному диполь-дипольному взаимодействию D_res/2π, Гц.

    M_c = d_ref/D_res, кг/моль; 617 Гц — цис-полиизопрен."""
    return np.asarray(D_res, dtype=float) / (2e3 * d_ref)


def dq_buildup(tau, D_res):
    """Нормированный двухквантовый сигнал: ½[1 − exp(−⅖D²τ²)]; τ — с, D_res/2π — Гц."""
    w = 2 * np.pi * D_res * np.asarray(tau, dtype=float)
    return 0.5 * (1 - np.exp(-0.4 * w**2))
