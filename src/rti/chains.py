"""Статистика идеальной цепи: модели свободно-сочленённой цепи, цепи с
фиксированным валентным углом и заторможенным вращением, персистентной
цепи; моделирование случайных блужданий; обратная функция Ланжевена.

Длины — в любых одинаковых единицах; углы — в радианах.
θ — угол между направлениями соседних связей (дополнение валентного угла
до π): для валентного угла 109,5° θ = 70,5°, cos θ = 1/3.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize


# --- Формулы ------------------------------------------------------------------

def r2_freely_jointed(n, b):
    """⟨R²⟩ свободно-сочленённой цепи из n звеньев длиной b."""
    return n * b ** 2


def r2_freely_rotating(n, l, theta):
    """⟨R²⟩ цепи с фиксированным углом θ между соседними связями и свободным
    вращением; точная формула для любого n (q = cos θ):
    n l² [(1+q)/(1−q) − 2q(1−qⁿ)/(n(1−q)²)]."""
    q = np.cos(theta)
    return n * l ** 2 * ((1 + q) / (1 - q) - 2 * q * (1 - q ** n) / (n * (1 - q) ** 2))


def c_inf_hindered(theta, cos_phi):
    """Характеристическое отношение цепи с фиксированным углом θ и
    независимым заторможенным вращением с симметричным потенциалом:
    C∞ = (1+cos θ)/(1−cos θ) · (1+⟨cos φ⟩)/(1−⟨cos φ⟩), φ = 0 — транс."""
    q = np.cos(theta)
    return (1 + q) / (1 - q) * (1 + cos_phi) / (1 - cos_phi)


def r2_wormlike(L, lp):
    """⟨R²⟩ персистентной (червеобразной) цепи контурной длины L с
    персистентной длиной lp: 2 lp L − 2 lp² (1 − e^(−L/lp))."""
    L = np.asarray(L, dtype=float)
    return 2 * lp * L - 2 * lp ** 2 * (1 - np.exp(-L / lp))


def kuhn_from_r2(r2, r_max):
    """Сегмент Куна b = ⟨R²⟩/R_max и число сегментов N = R_max²/⟨R²⟩."""
    return r2 / r_max, r_max ** 2 / r2


# --- Обратная функция Ланжевена ----------------------------------------------

def langevin(y):
    """L(y) = cth y − 1/y (при малых y — ряд y/3 − y³/45)."""
    y = np.asarray(y, dtype=float)
    small = np.abs(y) < 1e-4
    ys = np.where(small, 1.0, y)
    return np.where(small, y / 3 - y ** 3 / 45, 1 / np.tanh(ys) - 1 / ys)


def inverse_langevin(x):
    """y = L⁻¹(x) для 0 ≤ x < 1 (численно)."""
    x = float(x)
    if not 0 <= x < 1:
        raise ValueError("аргумент обратной функции Ланжевена должен быть в [0, 1)")
    if x == 0:
        return 0.0
    hi = 1.0 / (1.0 - x) + 3.0          # L(y) > 1 − 1/y ⇒ корень меньше 1/(1−x)
    return optimize.brentq(lambda y: float(langevin(y)) - x, 1e-12, hi)


# --- Моделирование ------------------------------------------------------------

def _random_unit_vectors(shape, rng):
    v = rng.standard_normal(shape + (3,))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def freely_jointed_bonds(n_chains, n, rng, b=1.0):
    """Векторы связей свободно-сочленённых цепей, массив (n_chains, n, 3)."""
    return b * _random_unit_vectors((n_chains, n), rng)


def rotating_bonds(n_chains, n, theta, rng, phi_sampler=None, l=1.0):
    """Векторы связей цепей с фиксированным углом θ между соседними связями.
    Угол внутреннего вращения φ отсчитывается от транс-положения (φ = 0 —
    плоский зигзаг); phi_sampler(size, rng) → массив φ; по умолчанию вращение
    свободное (φ равномерно на [0, 2π))."""
    if phi_sampler is None:
        phi_sampler = lambda size, r: r.uniform(0, 2 * np.pi, size)
    u = np.empty((n_chains, n, 3))
    u[:, 0] = _random_unit_vectors((n_chains,), rng)
    # вторая связь: свободный поворот вокруг первой
    prev = _random_unit_vectors((n_chains,), rng)
    ct, st_ = np.cos(theta), np.sin(theta)
    for i in range(1, n):
        cur = u[:, i - 1]
        ref = prev if i == 1 else u[:, i - 2]
        e1 = ref - np.sum(ref * cur, axis=1, keepdims=True) * cur
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(cur, e1)
        phi = phi_sampler(n_chains, rng)[:, None]
        u[:, i] = ct * cur + st_ * (np.cos(phi) * e1 + np.sin(phi) * e2)
    return l * u


def end_to_end(bonds):
    """Векторы между концами цепей: сумма векторов связей."""
    return bonds.sum(axis=1)


def gyration_radius2(bonds):
    """Квадрат радиуса инерции каждой цепи (атомы — в концах связей)."""
    pos = np.concatenate([np.zeros_like(bonds[:, :1]), np.cumsum(bonds, axis=1)], axis=1)
    c = pos.mean(axis=1, keepdims=True)
    return ((pos - c) ** 2).sum(axis=2).mean(axis=1)
