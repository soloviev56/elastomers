"""Статистический контроль качества: константы контрольных карт Шухарта,
пределы карт X̄–R, индексы воспроизводимости процесса, предел
повторяемости и оперативная характеристика выборочного контроля.

Все формулы предполагают независимые нормально распределённые результаты.
"""
from __future__ import annotations

import numpy as np
from scipy import integrate, stats

_PHI = stats.norm.cdf


def d2(n):
    """Среднее размаха выборки объёма n из N(0, 1):
    d2 = ∫ [1 − Φ(x)ⁿ − (1 − Φ(x))ⁿ] dx."""
    f = lambda x: 1 - _PHI(x) ** n - (1 - _PHI(x)) ** n
    return integrate.quad(f, -np.inf, np.inf)[0]


def d3(n):
    """Стандартное отклонение размаха выборки объёма n из N(0, 1).

    E[R²] = 2 ∫∫_{x<y} [1 − Φ(y)ⁿ − (1 − Φ(x))ⁿ + (Φ(y) − Φ(x))ⁿ] dx dy.
    """
    def g(x, y):
        Fx, Fy = _PHI(x), _PHI(y)
        return 1 - Fy ** n - (1 - Fx) ** n + (Fy - Fx) ** n
    L = 9.0
    er2 = 2 * integrate.dblquad(g, -L, L, lambda y: -L, lambda y: y,
                                epsabs=1e-10)[0]
    return float(np.sqrt(er2 - d2(n) ** 2))


def xbar_r_constants(n):
    """Константы карт X̄–R: A2 = 3/(d2√n), D3 = max(0, 1 − 3d3/d2),
    D4 = 1 + 3d3/d2."""
    a, b = d2(n), d3(n)
    return {"d2": a, "d3": b, "A2": 3 / (a * np.sqrt(n)),
            "D3": max(0.0, 1 - 3 * b / a), "D4": 1 + 3 * b / a}


def xbar_r_limits(subgroups):
    """Центральные линии и контрольные пределы карт X̄ и R по массиву
    подгрупп формы (k, n). Возвращает dict с массивами xbar, R и пределами."""
    x = np.asarray(subgroups, dtype=float)
    n = x.shape[1]
    c = xbar_r_constants(n)
    xbar, R = x.mean(axis=1), np.ptp(x, axis=1)
    xx, Rb = xbar.mean(), R.mean()
    return {"xbar": xbar, "R": R, "center": xx, "Rbar": Rb,
            "UCL": xx + c["A2"] * Rb, "LCL": xx - c["A2"] * Rb,
            "UCL_R": c["D4"] * Rb, "LCL_R": c["D3"] * Rb,
            "sigma": Rb / c["d2"]}


def capability(mean, sigma, lsl, usl):
    """Индексы Cp = (USL − LSL)/6σ, Cpk = min(USL − μ, μ − LSL)/3σ и доля
    продукции вне допуска при нормальном распределении."""
    cp = (usl - lsl) / (6 * sigma)
    cpk = min(usl - mean, mean - lsl) / (3 * sigma)
    out = _PHI((lsl - mean) / sigma) + 1 - _PHI((usl - mean) / sigma)
    return cp, cpk, float(out)


def arl_xbar(shift, n, k=3.0):
    """Средняя длина серии до сигнала карты X̄ с пределами ±kσ/√n при
    смещении среднего на shift·σ: ARL = 1/p."""
    z = shift * np.sqrt(n)
    p = 1 - _PHI(k - z) + _PHI(-k - z)
    return 1 / p


def repeatability_factor(prob=0.95):
    """Множитель предела повторяемости r = f·s_r: разность двух независимых
    результатов имеет σ√2, поэтому f = z_{(1+P)/2}·√2 (≈ 2,8 при P = 0,95)."""
    return stats.norm.ppf((1 + prob) / 2) * np.sqrt(2)


def oc_curve(p, n, c):
    """Вероятность приёмки партии планом (n, c): принять, если число
    дефектных в выборке ≤ c (биномиальное приближение)."""
    return stats.binom.cdf(c, n, p)
