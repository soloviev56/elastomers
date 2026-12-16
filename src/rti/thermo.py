"""Теплофизические свойства резиновых смесей.

Модели смесей — линейные (по массовым долям), достаточные для инженерных оценок.
Для точных расчётов подставляйте измеренные cp(T), k(T). Для теплоносителей
(пар, масло, вода) можно использовать CoolProp (подключается отдельно).
"""
from __future__ import annotations

import numpy as np


def thermal_diffusivity(k: float, rho: float, cp: float) -> float:
    """Температуропроводность a = k / (rho * cp), м^2/с."""
    if rho <= 0 or cp <= 0:
        raise ValueError("rho и cp должны быть > 0")
    return k / (rho * cp)


def mixing_rule(values, fractions, normalize: bool = True) -> float:
    """Линейное правило смеси: свойство = sum(f_i * v_i).

    fractions — массовые (или объёмные) доли. При normalize=True доли
    нормируются к единице.
    """
    values = np.asarray(values, dtype=float)
    fr = np.asarray(fractions, dtype=float)
    if values.shape != fr.shape:
        raise ValueError("values и fractions должны быть одной длины")
    if np.any(fr < 0):
        raise ValueError("доли не могут быть отрицательными")
    if normalize:
        s = fr.sum()
        if s <= 0:
            raise ValueError("сумма долей должна быть > 0")
        fr = fr / s
    return float(np.dot(values, fr))


def density_mix(densities, mass_fractions) -> float:
    """Плотность смеси по массовым долям: 1/rho = sum(w_i / rho_i)."""
    rho = np.asarray(densities, dtype=float)
    w = np.asarray(mass_fractions, dtype=float)
    if np.any(rho <= 0):
        raise ValueError("плотности должны быть > 0")
    w = w / w.sum()
    return float(1.0 / np.sum(w / rho))


# --- Теплофизика резиновых смесей (по данным предприятия, «Расчеты/Vulcan») ---
# Значения: cp — Дж/(кг·К); k — Вт/(м·К); rho — кг/м³.
INGREDIENTS = {
    "НК": {"cp": 1830.0, "k": 0.15, "rho": 920.0},
    "СКИ-3": {"cp": 1850.0, "k": 0.15, "rho": 915.0},
    "Белила цинковые": {"cp": 725.0, "k": 0.69, "rho": 5570.0},
    "Кислота стеариновая": {"cp": 1471.0, "k": 0.20, "rho": 920.0},
    "Белая сажа БС-120": {"cp": 669.0, "k": 0.24, "rho": 2100.0},
    "Техуглерод N339": {"cp": 870.0, "k": 0.91, "rho": 1860.0},
    "Тиурам": {"cp": 920.0, "k": 0.50, "rho": 1400.0},
    "Сера": {"cp": 690.0, "k": 0.05, "rho": 2015.0},
    "Сульфенамид Ц": {"cp": 1120.0, "k": 0.50, "rho": 1540.0},
    "Воск защитный": {"cp": 2889.0, "k": 0.15, "rho": 906.0},
    "Антиоксидант IPPD": {"cp": 1274.0, "k": 0.52, "rho": 1080.0},
    "Ацетонанил Н": {"cp": 1200.0, "k": 0.50, "rho": 1200.0},
}


def compound_thermophysics(mass_parts, ingredients=None, k_rule="linear"):
    """Теплофизические свойства смеси по массовым частям ингредиентов.

    mass_parts: dict{имя: масс.ч.}; ingredients: dict{имя: {cp,k,rho}}.
    k_rule: 'linear' (Σφ_i k_i), 'harmonic' (1/Σ(φ_i/k_i)) или 'geometric'.
    Возвращает dict: cp, rho, k, a, mass_frac, vol_frac, total_mass_parts.
    """
    ingredients = INGREDIENTS if ingredients is None else ingredients
    items = [(n, float(m)) for n, m in mass_parts.items() if m and m > 0]
    if not items:
        raise ValueError("нужно задать хотя бы один ингредиент с массой > 0")
    for n, _ in items:
        if n not in ingredients:
            raise KeyError(f"нет данных ингредиента: {n}")

    total_m = sum(m for _, m in items)
    w = {n: m / total_m for n, m in items}
    vols = {n: m / ingredients[n]["rho"] for n, m in items}
    vtot = sum(vols.values())
    phi = {n: vols[n] / vtot for n in vols}

    cp = sum(w[n] * ingredients[n]["cp"] for n in w)
    rho = 1.0 / sum(w[n] / ingredients[n]["rho"] for n in w)

    if k_rule == "linear":
        k = sum(phi[n] * ingredients[n]["k"] for n in phi)
    elif k_rule == "harmonic":
        k = 1.0 / sum(phi[n] / ingredients[n]["k"] for n in phi)
    elif k_rule == "geometric":
        k = float(np.exp(sum(phi[n] * np.log(ingredients[n]["k"]) for n in phi)))
    else:
        raise ValueError("k_rule: 'linear' | 'harmonic' | 'geometric'")

    return {"cp": float(cp), "rho": float(rho), "k": float(k),
            "a": float(k / (rho * cp)), "mass_frac": w, "vol_frac": phi,
            "total_mass_parts": float(total_m)}


# --- Теплопроводность наполненных резин и тепловые оценки -------------------

def wiener_bounds(k_m, k_f, phi):
    """Границы Винера для двухфазной смеси с объёмной долей φ фазы k_f:
    последовательное (1/k = (1−φ)/k_m + φ/k_f) и параллельное
    (k = (1−φ)k_m + φk_f) соединение слоёв. Возвращает (нижняя, верхняя)."""
    phi = np.asarray(phi, dtype=float)
    lower = 1.0 / ((1 - phi) / k_m + phi / k_f)
    upper = (1 - phi) * k_m + phi * k_f
    return lower, upper


def maxwell_conductivity(k_m, k_f, phi):
    """Теплопроводность матрицы k_m со сферическими включениями k_f при
    объёмной доле φ (Максвелл):
    k/k_m = [k_f + 2k_m + 2φ(k_f − k_m)] / [k_f + 2k_m − φ(k_f − k_m)].
    При k_f → ∞: k/k_m = (1 + 2φ)/(1 − φ)."""
    phi = np.asarray(phi, dtype=float)
    if np.isinf(k_f):
        return k_m * (1 + 2 * phi) / (1 - phi)
    d = k_f - k_m
    return k_m * (k_f + 2 * k_m + 2 * phi * d) / (k_f + 2 * k_m - phi * d)


def plate_heating_time(L, a, fraction_left):
    """Время, за которое недогрев центра пластины толщиной L (нагрев с обеих
    сторон, постоянная температура поверхности) уменьшится до доли
    `fraction_left` начального; первый член ряда:
    θ = (4/π)·exp(−π²at/L²) ⇒ t = L²/(π²a)·ln[4/(π·fraction_left)].
    Точно при fraction_left ≲ 0,6."""
    return L**2 / (np.pi**2 * a) * np.log(4 / (np.pi * fraction_left))


def cylinder_heat_buildup(q, R, k):
    """Наибольший перегрев оси длинного цилиндра радиуса R с равномерным
    тепловыделением q (Вт/м³) над температурой поверхности: ΔT = qR²/(4k)."""
    return q * R**2 / (4 * k)
