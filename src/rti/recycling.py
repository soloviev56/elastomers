"""Вторичная переработка: анализ Хорикса (золь и густота сетки), расшифровка
девулканизации, моделирование сетки, прочность резины с крошкой, энергия измельчения.

γ — число сшитых звеньев на среднечисленную цепь (одна сшивка — два сшитых звена);
распределение длин цепей наиболее вероятное. s — доля золя, nu — густота эластически активных цепей (любые единицы).
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def sol(gamma):
    """Доля золя: s + √s = 1/γ (выше точки геля γ = 1/2)."""
    g = np.asarray(gamma, float)
    return np.where(g > 0.5, ((np.sqrt(1 + 4 / g) - 1) / 2) ** 2, 1.0)


def crosslink_index(s):
    """γ по доле золя."""
    s = np.asarray(s, float)
    return 1 / (s + np.sqrt(s))


def loss_chain(s, s0):
    """Потеря густоты сетки 1 − ν/ν₀, если рвутся только цепи."""
    return 1 - ((1 - np.sqrt(s)) / (1 - np.sqrt(s0))) ** 2


def loss_crosslink(s, s0):
    """То же, если рвутся только сшивки."""
    return 1 - crosslink_index(s) / crosslink_index(s0) * (1 - loss_chain(s, s0))


def decode(s, nu_ratio, s0):
    """По золю s и отношению ν/ν₀: (доля разорванных сшивок, разрывов на исходную цепь)."""
    left = np.asarray(nu_ratio, float) / (1 - loss_chain(s, s0))
    return 1 - left, left * crosslink_index(s0) / crosslink_index(s) - 1


def simulate(gamma0, cut_links=0.0, cut_chains=0.0, chains=4000, length=200, seed=0):
    """Золь случайной сетки. chains цепей средней длины length звеньев сшиты (γ₀ сшитых звеньев на цепь);
    удалена доля cut_links сшивок и сделано cut_chains разрывов на цепь."""
    rng = np.random.default_rng(seed)
    n = chains * length
    bond = rng.random(n - 1) > (1 + cut_chains) / length
    i = np.flatnonzero(bond)
    m = rng.binomial(int(gamma0 * chains / 2), 1 - cut_links)
    a, b = rng.integers(0, n, (2, m))
    r, c = np.concatenate([i, a]), np.concatenate([i + 1, b])
    _, lab = connected_components(coo_matrix((np.ones(len(r), bool), (r, c)), shape=(n, n)), directed=False)
    return 1 - np.bincount(lab).max() / n


def fracture_area(d):
    """Площадь разрыва на единицу объёма при дроблении до кубиков (шаров) d, м²/м³: 3/d."""
    return 3 / np.asarray(d, float)


def grinding_energy(d, T_c, rho=1150.0):
    """Наименьшая работа измельчения, кДж/кг: T_c·3/d/ρ; T_c в кДж/м², d в м."""
    return T_c * fracture_area(d) / rho
