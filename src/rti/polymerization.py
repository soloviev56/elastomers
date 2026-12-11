"""Кинетика радикальной полимеризации: стационарная концентрация радикалов,
скорость, длина кинетической цепи, степень полимеризации с передачей цепи
(уравнение Майо), расход регулятора, идеальная эмульсионная полимеризация
(Смит–Эварт, n̄ = 1/2).

Концентрации — моль/л, константы скорости — л/(моль·с) или с⁻¹, время — с.
Соглашение о константе обрыва: скорость исчезновения радикалов
R_t = 2 k_t [R·]² (как в гл. 2 книги Марка и др.).
"""
from __future__ import annotations

import numpy as np
from scipy import constants

R_GAS = constants.R
N_A = constants.N_A


def arrhenius(A, E, T):
    """k = A exp(−E/RT); E — Дж/моль, T — K."""
    return A * np.exp(-np.asarray(E, dtype=float) / (R_GAS * np.asarray(T, dtype=float)))


def steady_radicals(R_i, k_t):
    """Стационарная концентрация радикалов при R_i = 2 k_t [R·]²."""
    return np.sqrt(np.asarray(R_i, dtype=float) / (2 * k_t))


def rate(k_p, M, radicals):
    """Скорость полимеризации R_p = k_p [M][R·], моль/(л·с)."""
    return k_p * M * radicals


def kinetic_chain_length(k_p, M, R_i, k_t):
    """Длина кинетической цепи ν = R_p/R_i = k_p[M] / (2 (k_t R_i / 2)^½)."""
    return rate(k_p, M, steady_radicals(R_i, k_t)) / R_i


def xn_from_nu(nu, combination_fraction):
    """Среднечисловая степень полимеризации без передачи цепи: X_n = 2ν/(2 − δ_c),
    δ_c — доля актов обрыва рекомбинацией (1 — только рекомбинация, X_n = 2ν)."""
    return 2 * np.asarray(nu, dtype=float) / (2 - combination_fraction)


def mayo(xn0, C_S, S_over_M):
    """Уравнение Майо: 1/X_n = 1/X_n0 + C_S [S]/[M]."""
    return 1.0 / (1.0 / xn0 + C_S * np.asarray(S_over_M, dtype=float))


def regulator_left(conversion, C_S):
    """Доля оставшегося регулятора при конверсии мономера x:
    d ln[S]/d ln[M] = C_S ⇒ [S]/[S]₀ = (1 − x)^C_S."""
    return (1 - np.asarray(conversion, dtype=float)) ** C_S


def smith_ewart_radicals(N_particles, n_bar=0.5):
    """Эффективная концентрация радикалов в идеальной эмульсионной системе:
    n̄ N / N_A, моль на литр (N — число частиц в литре)."""
    return n_bar * np.asarray(N_particles, dtype=float) / N_A


def smith_ewart_xn(k_p, M_particle, R_i, N_particles):
    """Длина цепи в идеальной эмульсионной полимеризации: цепь растёт, пока в
    частицу не войдёт следующий радикал; частота входа ρ = R_i N_A / N."""
    rho = np.asarray(R_i, dtype=float) * N_A / N_particles
    return k_p * M_particle / rho


def chain_lengths_mc(p, n_chains, rng, combination=False):
    """Длины цепей при постоянной вероятности роста p (обрыв
    диспропорционированием/передачей — геометрическое распределение);
    при combination=True цепи попарно соединяются рекомбинацией."""
    x = rng.geometric(1 - p, size=(2 * n_chains if combination else n_chains))
    if combination:
        x = x[:n_chains] + x[n_chains:]
    return x


def averages(x):
    """Среднечисловая и среднемассовая длины по набору цепей."""
    x = np.asarray(x, dtype=float)
    return x.mean(), (x ** 2).sum() / x.sum()
