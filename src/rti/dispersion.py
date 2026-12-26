"""Диспергирование: разрыв и эрозия агломератов, проходы через зазор ротора,
переориентация слоёв, статистика проб, масштабирование смесителя.

Радиусы — мкм, напряжения — кПа, энергия — МДж/м³ (= 1000 кПа), если не указано иное.
Законы разрыва и эрозии — по опытам Collin et al. (2013) с сажей в БСК.
"""
from __future__ import annotations

import numpy as np

# марка: (α, мкм³/(кПа·ед. деформации); порог эрозии, кПа)
EROSION = {"N234": (0.018, 71.0), "N326": (0.013, 72.0), "N347": (0.020, 65.0)}


def doublet_force(tau, r1, r2, flow="shear"):
    """Наибольшая сила, раздвигающая два касающихся шара, Н (τ в Па, r в м):
    3π·τ·r1·r2 при сдвиге, 6π·τ·r1·r2 при одноосном растяжении (τ = μ·скорость)."""
    return {"shear": 3, "extension": 6}[flow] * np.pi * tau * r1 * r2


def fit_rupture(R, tau, R_ref=50.0):
    """Подбор τ_c = τ_ref·(R/R_ref)^(−X): возвращает (τ_ref, X)."""
    b, a = np.polyfit(np.log(np.asarray(R, float) / R_ref), np.log(tau), 1)
    return float(np.exp(a)), float(-b)


def surviving_radius(tau, tau_ref, X, R_ref=50.0):
    """Наибольший радиус комка, который выдерживает напряжение τ."""
    return R_ref * (tau_ref / np.asarray(tau, float)) ** (1 / X)


def eroded_volume(tau, strain, grade="N234"):
    """Убыль R³, мкм³: α·(τ − τ_э)·γ; ниже порога — ноль."""
    a, t0 = EROSION[grade]
    return a * np.clip(np.asarray(tau, float) - t0, 0, None) * strain


def eroded_by_energy(E, tau, grade="N234"):
    """То же через энергию E, МДж/м³: деформация γ = E/τ."""
    return eroded_volume(tau, np.asarray(E, float) * 1e3 / tau, grade)


def radius_after(R0, dR3):
    """Радиус комка после убыли R³ на dR3."""
    return np.cbrt(np.clip(np.asarray(R0, float) ** 3 - dR3, 0, None))


def layer_thinning(gamma, step=None):
    """Во сколько раз тоньше стал слой при общей деформации γ: без переориентации
    √(1+γ²); с поворотом слоёв поперёк сдвига через каждые step единиц — произведение."""
    gamma = np.asarray(gamma, float)
    if step is None:
        return np.sqrt(1 + gamma**2)
    n = np.floor(gamma / step)
    return (1 + step**2) ** (n / 2) * np.sqrt(1 + (gamma - n * step) ** 2)


def gap_turnover(volume, D, width, h, rpm, tips=4, K=0.0):
    """Среднее время между проходами через зазор, с. volume — объём смеси, м³;
    расход одного гребня h·V·width·(1+K)/2, V — скорость гребня; tips — число гребней."""
    V = np.pi * D * rpm / 60
    return volume / (tips * h * V * width * (1 + K) / 2)


def passed_less(k, mean):
    """Доля смеси, прошедшая зазор меньше k раз (распределение Пуассона)."""
    term, s = np.exp(-mean), 0.0
    for i in range(k):
        s, term = s + term, term * mean / (i + 1)
    return s


def random_cv(p, n):
    """Коэффициент вариации концентрации в пробе из n «частиц» при идеально случайной смеси."""
    return np.sqrt((1 - p) / (p * n))
