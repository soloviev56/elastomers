"""Смеси эластомеров: фазы, распределение вулканизующих агентов и наполнителя.

Доли phi — объёмные; размеры, коэффициенты диффузии и время — в одной
согласованной системе единиц.
"""

import numpy as np

from .relaxation import wlf_log_aT
from .solutions import R


# --- Совместимость -------------------------------------------------------------

def miscibility_gap(M1, M2, rho=0.93, V_ref=100.0, T=298.15):
    """Наибольшая |δ₁ − δ₂| (МПа^½), при которой смесь ещё однофазна при любом составе."""
    r1, r2 = (M / rho / V_ref for M in (M1, M2))
    chi_c = 0.5 * (r1**-0.5 + r2**-0.5)**2
    return float(np.sqrt(chi_c * R * T / V_ref))


# --- Морфология ----------------------------------------------------------------

def inversion_fraction(eta1, eta2):
    """Доля компонента 1 в точке обращения фаз: φ₁/φ₂ = η₁/η₂."""
    return eta1 / (eta1 + eta2)


def domain_diameter(area):
    """Диаметр круга, равного по площади сечению частицы."""
    return 2 * np.sqrt(np.asarray(area, dtype=float) / np.pi)


# --- Вулканизация --------------------------------------------------------------

def equalization_time(d, D):
    """Порядок времени выравнивания концентрации в области размером d: d²/D."""
    return d**2 / D


def crosslink_split(mean, phi1, K, k_ratio=1.0):
    """Плотности сшивания фаз при быстрой диффузии агента.

    K = c₁/c₂ — распределение агента, k_ratio = k₁/k₂ — отношение констант
    скорости: ν₁/ν₂ = K·k₁/k₂ в любой момент; mean — средняя по объёму."""
    q = K * k_ratio
    nu2 = mean / (phi1 * q + 1 - phi1)
    return q * nu2, nu2


# --- Свойства ------------------------------------------------------------------

def permeability(P_matrix, P_disp, phi_disp):
    """Проницаемость матрицы со сферами другой фазы (Максвелл)."""
    a = P_disp / P_matrix
    return P_matrix * (a + 2 - 2 * phi_disp * (1 - a)) / (a + 2 + phi_disp * (1 - a))


def bicontinuous(values, phi, n=0.2):
    """Свойство смеси с двумя непрерывными фазами (Дэвис): Pⁿ = Σφ·Pⁿ, n = 1/5."""
    return sum(f * np.asarray(v)**n for f, v in zip(phi, values))**(1 / n)


def phase_modulus(T, Tg, freq=10.0, Eg=2e9, Er=1.5e6, a=0.6, tau_g=100.0):
    """Комплексный модуль фазы, Па: дробная модель Зенера и ВЛФ; ниже Tg − 40 сдвиг заморожен."""
    dT = np.maximum(np.asarray(T, dtype=float) - Tg, -40.0)
    x = (2j * np.pi * freq * tau_g * 10**wlf_log_aT(dT))**a
    return Er + (Eg - Er) * x / (1 + x)
