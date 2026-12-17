"""Состав резиновой смеси в массовых частях на 100 м.ч. каучука (phr):
пересчёт в массовые и объёмные доли, плотность смеси по правилу
аддитивности объёмов.

Рецептура задаётся словарём {ингредиент: (м.ч., плотность в г/см³)}.
"""
from __future__ import annotations


def total_phr(recipe):
    """Сумма массовых частей рецептуры."""
    return sum(p for p, _ in recipe.values())


def mass_fractions(recipe):
    """Массовые доли ингредиентов: w_i = p_i / Σp."""
    s = total_phr(recipe)
    return {k: p / s for k, (p, _) in recipe.items()}


def volumes(recipe):
    """Объёмы ингредиентов в см³ на (Σp) г смеси: V_i = p_i / ρ_i."""
    return {k: p / rho for k, (p, rho) in recipe.items()}


def volume_fractions(recipe):
    """Объёмные доли ингредиентов: φ_i = V_i / ΣV."""
    v = volumes(recipe)
    s = sum(v.values())
    return {k: vi / s for k, vi in v.items()}


def density(recipe):
    """Плотность смеси (аддитивность объёмов): ρ = Σp / Σ(p_i/ρ_i), г/см³."""
    return total_phr(recipe) / sum(volumes(recipe).values())


def price_per_mass(recipe, prices):
    """Цена единицы массы смеси — средняя по массе: Σ(p_i·c_i)/Σp.

    prices — {ингредиент: цена единицы массы}; единицы цены сохраняются.
    """
    return sum(p * prices[k] for k, (p, _) in recipe.items()) / total_phr(recipe)


def price_per_volume(recipe, prices):
    """Цена единицы объёма смеси: (цена единицы массы) × ρ.

    При ценах за кг и ρ в г/см³ (= кг/дм³) результат — цена за дм³ (литр).
    """
    return price_per_mass(recipe, prices) * density(recipe)


def same_volume_phr(p_old, rho_old, rho_new):
    """Массовые части заменителя, занимающие тот же объём: p·ρ_new/ρ_old."""
    return p_old * rho_new / rho_old


def phr_for_volume_fraction(recipe, filler_density, phi):
    """Сколько м.ч. наполнителя плотностью filler_density добавить к
    рецептуре recipe, чтобы его объёмная доля в смеси стала phi:
    p_f = ρ_f·φ/(1 − φ)·Σ(p_i/ρ_i)."""
    if not 0.0 <= phi < 1.0:
        raise ValueError("φ должна лежать в [0, 1)")
    return filler_density * phi / (1.0 - phi) * sum(volumes(recipe).values())


def batch_mass(free_volume, fill_factor, rho):
    """Масса заправки закрытого смесителя: V_своб·k_з·ρ (Дик, 2010, табл. 23.1).

    free_volume в дм³ (л), rho в г/см³ (= кг/дм³) → масса в кг.
    """
    return free_volume * fill_factor * rho


def batch_masses(recipe, batch):
    """Массы ингредиентов на заправку массой batch: m_i = batch·w_i."""
    return {k: batch * w for k, w in mass_fractions(recipe).items()}
