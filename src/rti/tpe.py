"""Термоэластопласты: микрофазы блок-сополимеров, физическая сетка, жёсткие сегменты.

Массы блоков — г/моль, плотности — г/см³, длины — нм, температура — K, напряжения — Па.
"""

import numpy as np
from scipy import constants

R, N_A = constants.R, constants.N_A

# Пара полистирол — полибутадиен: χ = 0,019 + 21,6/T на отрезок объёмом 101 Å³
# (Papadakis et al., 1996, по базе 3PDB Чикагского университета).
CHI_PS_PB = (0.019, 21.6)
V_SEGMENT = 101e-24 * N_A            # см³/моль
RHO_PS, RHO_PB = 1.05, 0.90


def chi_ps_pb(T):
    """Параметр взаимодействия ПС — ПБ при температуре T."""
    return CHI_PS_PB[0] + CHI_PS_PB[1] / T


def segments(M, rho, V=V_SEGMENT):
    """Число отрезков объёмом V (см³/моль) в блоке массой M."""
    return M / rho / V


def volume_fraction(w, rho1, rho2):
    """Объёмная доля компонента 1 по его массовой доле w."""
    return w / rho1 / (w / rho1 + (1 - w) / rho2)


def lamellar_period(N, chi, b):
    """Период ламелей двухблочного сополимера при сильном разделении: (32/π²√6)^⅓ b N^⅔ χ^⅙.

    Трёхблочный АВА заменяют двухблочным половинной длины."""
    return (32 / (np.pi**2 * np.sqrt(6)))**(1 / 3) * b * N**(2 / 3) * chi**(1 / 6)


def blocks_per_domain(d, M, rho=RHO_PS):
    """Число блоков массой M в шаровом домене диаметром d."""
    return np.pi * d**3 / 6 * 1e-21 * rho * N_A / M


def sphere_gap(d, phi):
    """Зазор между поверхностями соседних шаров в объёмно-центрированной решётке."""
    a = (2 * np.pi * d**3 / 6 / phi)**(1 / 3)
    return np.sqrt(3) / 2 * a - d


def network_modulus(M, rho, T, phi=0.0):
    """Модуль сдвига ρRT/M с поправкой Гута — Голда на жёсткие домены."""
    return rho * 1e6 * R * T / M * (1 + 2.5 * phi + 14.1 * phi**2)


def hard_segment_distribution(x_ext, n):
    """Доля жёстких сегментов из n диизоцианатов; x_ext — мольная доля удлинителя среди диолов."""
    n = np.asarray(n)
    return (1 - x_ext) * x_ext**(n - 1)


def hard_mass_fraction(iso, ext, M_iso, M_ext, M_soft):
    """Массовая доля жёстких сегментов; на 1 моль олигодиола iso диизоцианата и ext удлинителя."""
    m = iso * M_iso + ext * M_ext
    return m / (m + M_soft)
