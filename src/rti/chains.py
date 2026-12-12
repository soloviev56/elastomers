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
    phis = np.stack([phi_sampler(n_chains, rng) for _ in range(1, n)], axis=1) if n > 1 \
        else np.empty((n_chains, 0))
    return bonds_from_angles(phis, theta, rng, l)


def bonds_from_angles(phis, theta, rng, l=1.0):
    """Векторы связей по заданным углам внутреннего вращения: phis — массив
    (n_chains, n − 1), φ связи i (i = 1…n−1) задаёт её положение
    относительно связей i−1 и i−2; φ = 0 — транс."""
    n_chains, n = phis.shape[0], phis.shape[1] + 1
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
        phi = phis[:, i - 1][:, None]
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


# --- Поворотно-изомерная модель ----------------------------------------------
#
# Три поворотных изомера: транс (φ = 0) и два гош (φ = ±φ_g). Энергия гош
# выше транс на E_g; последовательность «гош одного знака — гош другого»
# (g±g∓, «пентановый эффект») штрафуется дополнительной энергией E_w.
# Матрица статистических весов (строки — изомер связи i−1, столбцы — связи i):
#     U = [[1, σ, σ], [1, σ, σω], [1, σω, σ]],  σ = e^(−E_g/RT), ω = e^(−E_w/RT).
# При E_w = 0 повороты независимы.

RIS_STATES = ("t", "g+", "g-")


def ris_weights(E_g, E_w, T):
    """Матрица статистических весов U (энергии — Дж/моль, T — K)."""
    from scipy.constants import R
    s, w = np.exp(-E_g / (R * T)), np.exp(-E_w / (R * T))
    return np.array([[1, s, s], [1, s, s * w], [1, s * w, s]])


def ris_markov(U):
    """Марковская цепь изомеров, эквивалентная длинной цепи с матрицей U:
    переходные вероятности P(a→b) и стационарные доли изомеров π."""
    vals, right = np.linalg.eig(U)
    k = np.argmax(vals.real)
    lam, r = vals[k].real, np.abs(right[:, k].real)
    vals_l, left = np.linalg.eig(U.T)
    l_ = np.abs(left[:, np.argmax(vals_l.real)].real)
    P = U * r[None, :] / (lam * r[:, None])
    pi = l_ * r / (l_ @ r)
    return P, pi


def _rotation(theta, phi):
    """Матрица перехода от системы координат связи i+1 к системе связи i
    (Флори); φ = 0 — транс."""
    ct, st_, cp, sp_ = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    return np.array([[ct, st_, 0.0],
                     [st_ * cp, -ct * cp, sp_],
                     [st_ * sp_, -ct * sp_, -cp]])


def c_inf_ris(theta, phis, P, pi):
    """Характеристическое отношение C∞ = 1 + 2 Σ_k ⟨l₀·l_k⟩/l² для цепи, в
    которой изомеры соседних связей образуют марковскую цепь (P, π);
    phis — углы φ изомеров. Сумма ряда — через блочную матрицу (I − M)⁻¹."""
    m = len(phis)
    Ts = [_rotation(theta, f) for f in phis]
    M = np.zeros((3 * m, 3 * m))
    for a in range(m):
        for b in range(m):
            M[3 * a:3 * a + 3, 3 * b:3 * b + 3] = P[a, b] * Ts[b]
    R0 = np.hstack([p * np.eye(3) for p in pi])              # (3, 3m)
    S = R0 @ M @ np.linalg.inv(np.eye(3 * m) - M)            # Σ_{k≥1}
    corr = sum(S[:, 3 * b:3 * b + 3] for b in range(m))
    return 1 + 2 * corr[0, 0]


def ris_sample(n_chains, n, P, pi, rng):
    """Последовательности изомеров (индексы) для n_chains цепей из n связей."""
    states = np.empty((n_chains, n), dtype=int)
    states[:, 0] = rng.choice(len(pi), size=n_chains, p=pi)
    cum = np.cumsum(P, axis=1)
    for i in range(1, n):
        u = rng.random(n_chains)[:, None]
        states[:, i] = (u > cum[states[:, i - 1]]).sum(axis=1)
    return np.minimum(states, len(pi) - 1)
