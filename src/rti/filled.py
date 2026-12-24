"""Механика наполненных резин: гидродинамическое усиление, эффекты Пейна и
Маллинза.

- Гут–Голд: X = 1 + 2,5φ + 14,1φ²; окклюдированный каучук — по Медалии через
  маслоёмкость (см³/100 г).
- Краус: модуль накопления и потерь от амплитуды; слагаемое Ульмера для G″.
- Огден–Роксбург: псевдоупругое размягчение при повторном растяжении.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

from .hyperelastic import invariants, yeoh


# --- Гидродинамическое усиление ---------------------------------------------------

def guth_gold(phi):
    """Коэффициент усиления X = 1 + 2,5φ + 14,1φ²."""
    phi = np.asarray(phi, float)
    return 1 + 2.5 * phi + 14.1 * phi**2


def effective_fraction(phi, oil):
    """Доля наполнителя с окклюдированным каучуком по маслоёмкости oil, см³/100 г
    (Медалия; Марк и др., гл. 8, с. 393): φ_c = (φ/2)[1 + (1 + 0,02139·oil)/1,46]."""
    return phi / 2 * (1 + (1 + 0.02139 * np.asarray(oil, float)) / 1.46)


# --- Эффект Пейна -------------------------------------------------------------------

def contacts(gamma, gamma_c, m):
    """Доля целых контактов N/N₀ = 1/[1 + (γ/γ_c)^2m]."""
    return 1 / (1 + (np.asarray(gamma, float) / gamma_c) ** (2 * m))


def kraus_storage(gamma, G0, Ginf, gamma_c, m):
    """G′(γ) = G∞ + (G₀ − G∞)·N/N₀."""
    return Ginf + (G0 - Ginf) * contacts(gamma, gamma_c, m)


def kraus_loss(gamma, Gm, gamma_c, m, dG2=0.0, gamma2=1.0):
    """G″(γ) = 2G_m·x^m/(1 + x^2m) + ΔG₂·e^(−γ/γ₂), x = γ/γ_c (второе слагаемое — Ульмер)."""
    g = np.asarray(gamma, float)
    x = (g / gamma_c) ** m
    return 2 * Gm * x / (1 + x**2) + dG2 * np.exp(-g / gamma2)


# --- Эффект Маллинза ------------------------------------------------------------------

def yeoh_energy(lam, C, mode="UT"):
    """W = Σ C_i0 (I₁ − 3)^i."""
    x = invariants(lam, mode)[0] - 3
    return C[0] * x + C[1] * x**2 + C[2] * x**3


def softening(W, Wmax, r, m, beta):
    """η = 1 − (1/r)·erf[(W_max − W)/(m + βW_max)]; m — в единицах W."""
    return 1 - erf(np.maximum(Wmax - W, 0) / (m + beta * Wmax)) / r


def softened_stress(lam, lam_max, C, r, m, beta):
    """Условное напряжение при одноосном растяжении образца, уже растянутого до lam_max."""
    lam = np.asarray(lam, float)
    eta = softening(yeoh_energy(lam, C), yeoh_energy(lam_max, C), r, m, beta)
    return np.where(lam < lam_max, eta, 1.0) * yeoh(lam, "UT", *C)
