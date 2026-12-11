"""Термодинамика и статистическая теория высокоэластичности.

Единицы СИ: напряжения и модули — Па, температура — K, концентрация цепей
сетки ν — моль/м³, плотность — кг/м³, теплоёмкость — Дж/(кг·К).
Напряжение σ — условное (на исходное сечение), см. conventions.qmd.
"""
from __future__ import annotations

import numpy as np
from scipy import constants

R = constants.R


def shear_modulus(nu, T):
    """Модуль сдвига аффинной гауссовой сетки G = νRT, Па."""
    return np.asarray(nu, dtype=float) * R * np.asarray(T, dtype=float)


def chains_from_modulus(G, T):
    """Обратная задача: ν = G/(RT), моль/м³."""
    return np.asarray(G, dtype=float) / (R * np.asarray(T, dtype=float))


def nominal_stress_uniaxial(lam, G):
    """Условное напряжение при одноосном растяжении несжимаемой сетки:
    σ = G(λ − λ⁻²)."""
    lam = np.asarray(lam, dtype=float)
    return G * (lam - lam ** -2)


def strain_energy_uniaxial(lam, G):
    """Плотность энергии деформации неогуковской сетки при одноосном
    растяжении W = (G/2)(λ² + 2/λ − 3), Дж/м³."""
    lam = np.asarray(lam, dtype=float)
    return 0.5 * G * (lam ** 2 + 2.0 / lam - 3.0)


def force_fixed_length(T, L, L_ref, T_ref, beta_vol, nR):
    """Сила идеальной гауссовой сетки при постоянной длине L и постоянном
    давлении с учётом теплового расширения.

    Отсчётное состояние — свободный образец длиной L_ref при T_ref (объём
    V_ref); среднеквадратичные размеры цепей сетки в нём равны
    невозмущённым и от температуры не зависят (идеальная резина,
    f_e = 0). При нагреве объём растёт: v = V/V_ref = 1 + β_V(T − T_ref).
    Свободная энергия ΔA = (nRT/2)(λ*² + 2v/λ* − 3), λ* = L/L_ref, откуда
        F = (nRT / L_ref) · (λ* − v·λ*⁻²).
    Свободная длина при T равна L_ref·v^(1/3). nR — число молей цепей,
    умноженное на R, Дж/К. Возвращает силу в ньютонах.
    """
    T = np.asarray(T, dtype=float)
    v = 1.0 + beta_vol * (T - T_ref)
    lam = L / L_ref
    return nR * T / L_ref * (lam - v * lam ** -2)


def inversion_extension(beta_vol, T):
    """Кратность удлинения (относительно свободной длины при той же
    температуре) в точке термоэластической инверсии (∂F/∂T)_{L,p} = 0
    для идеальной сетки:  λ³ = 1 + β_V·T,  т. е. λ ≈ 1 + β_V·T/3."""
    return (1.0 + beta_vol * np.asarray(T, dtype=float)) ** (1.0 / 3.0)


def adiabatic_temperature_rise(lam, G, rho, cp):
    """Нагрев идеальной резины при обратимом адиабатическом растяжении,
    первое приближение: вся работа деформации переходит в теплоту,
    ΔT = W/(ρ·c_p), K. Тепловое расширение и кристаллизация не учтены."""
    return strain_energy_uniaxial(lam, G) / (rho * cp)


def energetic_fraction(T, f, beta_vol, lam=None, at="length"):
    """Энергетическая доля силы f_e/f по зависимости силы от температуры.

    T, f — массивы температур (K) и значений f при постоянном давлении.
    По наклону d ln(f/T)/dT (линейная регрессия) и поправке на тепловое
    расширение (Марк и др., 2011, гл. 4, ур. 61–62):
        at="length" — опыт при постоянной длине, f — сила:
            f_e/f = −T·d ln(f/T)/dT − β_V·T/(λ³ − 1);
        at="ratio"  — опыт при постоянной кратности λ относительно свободной
            длины при каждой температуре, f — напряжение на сечение
            свободного образца при той же температуре:
            f_e/f = −T·d ln(f/T)/dT − β_V·T/3.
    β_V — объёмный коэффициент теплового расширения, K⁻¹. Возвращает
    f_e/f при средней температуре ряда.
    """
    T = np.asarray(T, dtype=float)
    y = np.log(np.asarray(f, dtype=float) / T)
    slope = np.polyfit(T, y, 1)[0]
    Tm = float(T.mean())
    if at == "length":
        if lam is None:
            raise ValueError("для опыта при постоянной длине нужна кратность λ")
        correction = beta_vol * Tm / (lam ** 3 - 1.0)
    elif at == "ratio":
        correction = beta_vol * Tm / 3.0
    else:
        raise ValueError("at — 'length' или 'ratio'")
    return float(-Tm * slope - correction)


# --- Модели сеток: аффинная и фантомная, дефекты ------------------------------

def phantom_modulus(nu, T, f):
    """Модуль сдвига фантомной сетки G = (1 − 2/f) νRT (f — функциональность
    узлов; для идеальной сетки ξ = ν(1 − 2/f) — циклический ранг)."""
    return (1.0 - 2.0 / f) * shear_modulus(nu, T)


def chains_from_modulus_phantom(G, T, f):
    """Обратная задача для фантомной модели: ν = G / ((1 − 2/f) RT)."""
    return chains_from_modulus(G, T) / (1.0 - 2.0 / f)


def dangling_end_factor(Mc, Mn):
    """Поправка Флори на свободные концы первичных цепей: доля эластически
    активных цепей 1 − 2Mc/Mn (не меньше нуля)."""
    return np.clip(1.0 - 2.0 * np.asarray(Mc, dtype=float) / Mn, 0.0, None)


def nominal_stress_equibiaxial(lam, G):
    """Условное напряжение при равнодвухосном растяжении несжимаемой
    неогуковской сетки: σ = G(λ − λ⁻⁵)."""
    lam = np.asarray(lam, dtype=float)
    return G * (lam - lam ** -5)


def nominal_stress_pure_shear(lam, G):
    """Условное напряжение при чистом сдвиге (λ₂ = 1, λ₃ = 1/λ):
    σ = G(λ − λ⁻³)."""
    lam = np.asarray(lam, dtype=float)
    return G * (lam - lam ** -3)
