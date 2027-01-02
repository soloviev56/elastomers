"""Прочность наполненных и кристаллизующихся резин: работа разрушения,
опасный дефект, скачок прочности с надрезом, усиление местной деформации.

Единицы СИ: напряжения — Па, плотность энергии — Дж/м³, энергия раздира —
Дж/м², длины — м. Кривая растяжения задаётся массивами λ и условного σ.
"""
from __future__ import annotations

import numpy as np

from .filled import guth_gold
from .fracture import edge_cut_k

GROSCH = 410.0          # U_b = 410·U_d^(2/3), Дж/м³ (Grosch, Harwood, Payne, 1966)


def energy_density(lam, sigma):
    """Накопленная работа U(λ) = ∫σ dλ методом трапеций, с нуля в λ[0]."""
    lam, sigma = np.asarray(lam, dtype=float), np.asarray(sigma, dtype=float)
    return np.concatenate([[0.0], np.cumsum(np.diff(lam) * (sigma[1:] + sigma[:-1]) / 2)])


def grosch_breaking_energy(loss_fraction):
    """Работа разрушения по доле h = U_d/U_b, рассеянной к моменту разрыва:
    подстановка U_d = h·U_b в U_b = 410·U_d^(2/3) даёт U_b = 410³·h²."""
    return GROSCH**3 * np.asarray(loss_fraction, dtype=float) ** 2


def grosch_loss_fraction(U_b):
    """Обратная задача: какая доля работы должна рассеяться."""
    return np.sqrt(np.asarray(U_b, dtype=float) / GROSCH**3)


def flaw_size(T_c, U_b, lam_b):
    """Глубина краевого дефекта, который рвёт образец при U_b: c = 𝒯/(2kU)."""
    return T_c / (2 * edge_cut_k(lam_b) * U_b)


def tearing_energy(cut, U, lam):
    """𝒯 = 2kcU для полосы с краевым надрезом."""
    return 2 * edge_cut_k(lam) * cut * U


def strength_with_cut(cut, lam, sigma, T_low, T_high, lam_c):
    """Прочность полосы с краевым надрезом, если сопротивление раздиру растёт
    от T_low до T_high, как только вся полоса прошла кратность lam_c
    (кристаллизация в объёме). Возвращает (σ_b, λ_b)."""
    grid = np.linspace(lam[0], lam[-1], 4001)[1:]
    s = np.interp(grid, lam, sigma)
    U = energy_density(np.r_[lam[0], grid], np.r_[sigma[0], s])[1:]
    resist = np.where(grid < lam_c, T_low, T_high)
    torn = tearing_energy(cut, U, grid) >= resist
    i = np.argmax(torn) if torn.any() else len(grid) - 1
    return float(s[i]), float(grid[i])


def onset_strain(phi, onset_matrix):
    """Удлинение образца, при котором каучук между частицами достигает
    порога onset_matrix: местная деформация больше в X = 1 + 2,5φ + 14,1φ² раз."""
    return onset_matrix / guth_gold(phi)


def filler_fraction(phr, rho_filler, rho_rubber=0.92, other_phr=0.0, rho_other=1.3):
    """Объёмная доля наполнителя; other_phr — прочие ингредиенты."""
    v = phr / rho_filler
    return v / (100.0 / rho_rubber + v + other_phr / rho_other)
