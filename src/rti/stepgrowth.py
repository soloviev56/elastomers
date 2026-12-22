"""Ступенчатые процессы: поликонденсация и полиприсоединение.

p — глубина превращения групп, взятых в недостатке; r = N_A/N_B ≤ 1 —
отношение чисел групп (A — в недостатке). Степень полимеризации считается
по мономерным остаткам (обоих сортов). Основные допущения (Флори): все
группы одного сорта одинаково активны независимо от длины цепи, реакции
внутри молекул нет.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def carothers_dp(p, r=1.0):
    """Среднечисловая степень полимеризации линейного полимера:
    (1 + r)/(1 + r − 2rp); при r = 1 — уравнение Карозерса 1/(1 − p)."""
    return (1 + r) / (1 + r - 2 * r * p)


def flory_number(x, p):
    """Числовая доля x-меров (распределение Флори): p^(x−1)(1 − p)."""
    return p ** (np.asarray(x) - 1) * (1 - p)


def flory_weight(x, p):
    """Массовая доля x-меров: x p^(x−1)(1 − p)²."""
    return np.asarray(x) * flory_number(x, p) * (1 - p)


def mean_functionality(moles, functionalities):
    """Средняя функциональность смеси Σn_i f_i / Σn_i."""
    n, f = np.asarray(moles, float), np.asarray(functionalities, float)
    return (n * f).sum() / n.sum()


def gel_point_carothers(f_mean):
    """Точка гелеобразования по Карозерсу (x_n → ∞): 2/f_ср; оценка сверху."""
    return 2.0 / f_mean


def gel_point_flory_stockmayer(f, rho=1.0, r=1.0):
    """Критическая глубина превращения групп A (в недостатке) по Флори —
    Штокмайеру: p_c = [r(1 + ρ(f − 2))]^(−1/2); ρ — доля групп A или B,
    принадлежащая f-функциональному мономеру. Значение больше 1 означает,
    что геля не будет."""
    return 1.0 / np.sqrt(r * (1 + rho * (f - 2)))


def simulate(units, p, rng):
    """Случайная поликонденсация групп A с группами B.

    units — список (число молекул, групп A, групп B, масса); p — доля
    прореагировавших групп A. Возвращает (массы молекул, числа остатков в них).
    Циклы не запрещены, но в большой системе редки до точки гелеобразования.
    """
    n = np.array([u[0] for u in units], dtype=int)
    kind = np.repeat(np.arange(len(units)), n)
    fa = np.array([u[1] for u in units])[kind]
    fb = np.array([u[2] for u in units])[kind]
    mass = np.array([u[3] for u in units], dtype=float)[kind]
    a = np.repeat(np.arange(kind.size), fa)
    b = np.repeat(np.arange(kind.size), fb)
    m = int(round(p * a.size))
    if m > b.size:
        raise ValueError("групп B не хватает для заданной глубины превращения")
    a, b = rng.permutation(a)[:m], rng.permutation(b)[:m]
    graph = coo_matrix((np.ones(m), (a, b)), shape=(kind.size,) * 2)
    _, labels = connected_components(graph, directed=False)
    return np.bincount(labels, weights=mass), np.bincount(labels)
