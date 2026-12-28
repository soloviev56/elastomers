"""Реальные цепи: исключённый объём, набухание клубка, скейлинг растворов.

Размеры — в любых согласованных единицах; функции с молекулярной массой
принимают г/моль, нм и г/см³.
"""

from itertools import permutations, product

import numpy as np
from scipy import constants as const
from scipy.optimize import brentq

NU = 0.588                       # показатель размера цепи в хорошем растворителе (d = 3)


def pivot_walks(n, samples, rng, thin=20, avoid=True):
    """Блуждания из n шагов по простой кубической решётке методом поворотов.

    Случайный участок цепи поворачивается (отражается) вокруг случайного
    узла; при avoid=True конформации с самопересечением отвергаются.
    Возвращает массив (samples, 2): R² и R_g² через каждые thin попыток.
    """
    r = np.zeros((n + 1, 3), dtype=np.int64)
    r[:, 0] = np.arange(n + 1)                       # старт — вытянутая цепь
    base = 4 * n + 3
    code = np.array([1, base, base * base])          # узел → одно целое число
    out = np.empty((samples, 2))
    burn = 20 * thin + 5 * n                         # забыть вытянутый старт
    steps = burn + samples * thin
    turns = np.array([np.eye(3, dtype=np.int64)[list(p)] * s for p in permutations(range(3))
                      for s in product((-1, 1), repeat=3)])      # 48 симметрий куба
    joints, picks = rng.integers(1, n, steps), rng.integers(0, len(turns), steps)
    for step, (k, i) in enumerate(zip(joints, picks)):
        tail = (r[k + 1:] - r[k]) @ turns[i] + r[k]
        if not avoid or set((tail @ code).tolist()).isdisjoint((r[:k + 1] @ code).tolist()):
            r[k + 1:] = tail
        done = step - burn + 1
        if done > 0 and done % thin == 0:
            out[done // thin - 1] = ((r[-1] - r[0])**2).sum(), r.var(axis=0).sum()
    return out


def flory_exponent(d):
    """Показатель Флори ν = 3/(d + 2) в пространстве размерности d ≤ 4."""
    return 3 / (d + 2) if d < 4 else 0.5


def flory_alpha(z, k=4 / 3):
    """Коэффициент набухания α из уравнения Флори α⁵ − α³ = k z, z ≥ 0."""
    if z < 0:
        raise ValueError("уравнение записано для z ≥ 0")
    return brentq(lambda a: a**5 - a**3 - k * z, 1.0, 2 + (k * z)**0.2)


def overlap_concentration(M, Rg):
    """Концентрация перекрывания, г/см³: масса цепи в объёме шара радиуса R_g (нм)."""
    return 3 * M / (4 * np.pi * const.N_A * (Rg * 1e-7)**3)


def penetration(M, Rg, A2):
    """Ψ = A₂M²/(4π^{3/2} N_A R_g³): отношение объёма отталкивания к объёму клубка."""
    return A2 * M**2 / (4 * np.pi**1.5 * const.N_A * (Rg * 1e-7)**3)


def semidilute_exponents(nu=NU):
    """Показатели при c/c*: осмотическое давление, длина ξ, размер цепи R."""
    q = 3 * nu - 1
    return {"pi": 3 * nu / q, "xi": -nu / q, "R": -(nu - 0.5) / q}


def semidilute(c_ratio, R0, nu=NU):
    """ξ и R при c/c* ≥ 1, если в разбавленном растворе размер клубка R0."""
    e = semidilute_exponents(nu)
    x = np.asarray(c_ratio, dtype=float)
    return R0 * x**e["xi"], R0 * x**e["R"]
