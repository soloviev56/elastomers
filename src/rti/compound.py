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
