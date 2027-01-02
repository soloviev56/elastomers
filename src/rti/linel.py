"""Линейная теория упругости резины: предел несжимаемости, трубы и сферы, усадка в оснастке.

Статья: products/calculation/linear-elasticity-rubber.qmd. Единицы — СИ (или любые согласованные).
Гидростатическая функция Лавендела s = (σ₁ + σ₂ + σ₃)/(3G).
"""

import numpy as np
from scipy.special import ive


def poisson(K_over_G):
    """Коэффициент Пуассона по отношению K/G."""
    k = np.asarray(K_over_G, float)
    return (3 * k - 2) / (6 * k + 2)


def bulk_over_shear(mu):
    """K/G по коэффициенту Пуассона."""
    mu = np.asarray(mu, float)
    return 2 * (1 + mu) / (3 * (1 - 2 * mu))


def stress(strain, s, G, alpha=0.0, dT=0.0):
    """Тензор напряжений несжимаемого материала: 2G(ε − α·ΔT·I) + G·s·I."""
    e = np.asarray(strain, float)
    return 2 * G * (e - alpha * dT * np.eye(3)) + G * s * np.eye(3)


def tube_free(r, R1, R2, p, G, K=np.inf):
    """Длинная труба (ε_z = 0), давление p внутри, снаружи свободна: u, σ_r, σ_θ."""
    r = np.asarray(r, float)
    c = 0.0 if np.isinf(K) else 3 * G / (3 * K + G)          # 1 − 2μ
    a = p * R1**2 / (R2**2 - R1**2)
    return a / (2 * G) * (c * r + R2**2 / r), a * (1 - R2**2 / r**2), a * (1 + R2**2 / r**2)


def tube_fixed(r, R1, R2, p, G, K=np.inf):
    """То же в жёсткой обойме, u(R₂) = 0: u, σ_r, σ_θ."""
    r = np.asarray(r, float)
    if np.isinf(K):
        return 0 * r, 0 * r - p, 0 * r - p
    inv = (3 * K + G) / (3 * G)                               # 1/(1 − 2μ)
    C = -p / (2 * G * (R2**2 / R1**2 + inv))
    return C * (r - R2**2 / r), 2 * G * C * (inv + R2**2 / r**2), 2 * G * C * (inv - R2**2 / r**2)


def sphere_free(r, R1, R2, p, G):
    """Полый несжимаемый шар под внутренним давлением: u, σ_r, σ_θ."""
    r = np.asarray(r, float)
    C = p * R1**3 * R2**3 / (4 * G * (R2**3 - R1**3))
    return C / r**2, 4 * G * C * (R2**-3.0 - r**-3.0), 4 * G * C * (R2**-3.0 + r**-3.0 / 2)


def disk_modulus(Phi, G, K=np.inf):
    """Модуль сжатия тонкого привулканизированного диска; Φ = R/(2h)."""
    if np.isinf(K):
        return 6 * G * Phi**2
    x = np.sqrt(48 * G / K) * Phi                             # κR, κ² = 12G/(Kh²)
    return K * (1 - 2 * ive(1, x) / (x * ive(0, x)))


def cooling_stress(Phi, G, alpha, dT, K=np.inf):
    """Среднее растягивающее напряжение в диске между неподвижными плитами при охлаждении на dT."""
    return disk_modulus(Phi, G, K) * 3 * alpha * dT
