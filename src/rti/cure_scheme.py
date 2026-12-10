"""Механистическая кинетика вулканизации (10-компонентная схема).

Схема реакций (по расчёту пользователя, папка «Расчеты/Vulcan»):

    U + A  => U*        k0
    S + U* => D + A     k1
    D + R  => DR + U    k2
    2·DR   => RDR       k3
    2·DR   => RDR*      k4
    RDR*   => R*        k5

Степень сшивания ξ = (RDR + RDR*) / S0, степень деструкции = R* / S0.
Температурная зависимость констант — Аррениус: k(T) = A·exp(−E/(R·T)).

Параметры и начальные концентрации передаются аргументами (не хардкодятся);
наборы из расчёта пользователя доступны в ARRHENIUS_SETS.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

R_GAS = 8.314462618  # Дж/(моль·К)

SPECIES = ["U", "A", "U*", "S", "D", "R", "DR", "RDR", "RDR*", "R*"]

# Физический смысл компонентов (по расчёту предприятия)
SPECIES_LABELS = {
    "U": "ускоритель",
    "A": "активатор",
    "U*": "промежуточный комплекс",
    "S": "сера",
    "D": "действительный агент вулканизации",
    "R": "каучук",
    "DR": "подвеска",
    "RDR": "устойчивая сшивка",
    "RDR*": "неустойчивая сшивка",
    "R*": "продукт деструкции",
}
# Концентрации относительные: параметризация по реометрическим кривым.

# Начальные концентрации из расчёта пользователя
Y0 = np.array([0.0422588, 0.032963689, 0.0, 0.136856171,
               0.0, 1.0, 0.0, 0.0, 0.0, 0.0])

S0 = float(Y0[3])

# Наборы Аррениуса из расчёта пользователя
ARRHENIUS_SETS = {
    "set1": {
        "A": [4.50e10, 1.21e07, 1.71e06, 1.10e09, 7.80e09, 1.80e09],
        "E": [92514.5, 51898.6, 52654.3, 88725.4, 95762.2, 103000.0],
    },
    "set2": {
        "A": [2.10e10, 5.80e06, 7.8592e05, 5.21e08, 3.58e10, 1.50e10],
        "E": [92116.1, 49760.4, 55921.9, 85433.9, 100446.0, 108205.0],
    },
}

# Кинетические константы k0..k5, подобранные при 145 °C (consts.csv)
K_FITTED_145 = np.array([1.226731139549041283e-01, 3.975366650873443763e+00,
                         4.489424419264357313e-01, 2.746066877082235314e-04,
                         1.146865415245363869e-03, 2.406019126700596322e-03])


def arrhenius_k(temp_c, A, E) -> list[float]:
    """k0..k5 по Аррениусу при температуре temp_c (°C)."""
    T = np.asarray(temp_c, dtype=float) + 273.15
    return [float(A[i] * np.exp(-E[i] / (R_GAS * T))) for i in range(6)]


def _rhs(y, k):
    U, A, Ust, S, D, Rr, DR, RDR, RDRs, Rs = y
    return [
        -k[0] * U * A + k[2] * D * Rr,            # U
        -k[0] * U * A + k[1] * S * Ust,           # A
        k[0] * U * A - k[1] * S * Ust,            # U*
        -k[1] * S * Ust,                          # S
        k[1] * S * Ust - k[2] * D * Rr,           # D
        -k[2] * D * Rr + k[5] * RDRs,             # R
        k[2] * D * Rr - 2 * k[3] * DR ** 2 - 2 * k[4] * DR ** 2,  # DR
        k[3] * DR ** 2,                           # RDR
        k[4] * DR ** 2 - k[5] * RDRs,             # RDR*
        k[5] * RDRs,                              # R*
    ]


def _pack(t, y):
    res = {"t": np.asarray(t, dtype=float)}
    for i, name in enumerate(SPECIES):
        res[name] = y[:, i]
    res["xi_cross"] = (res["RDR"] + res["RDR*"]) / S0
    res["xi_destr"] = res["R*"] / S0
    return res


def simulate(t, temp_c, *, k=None, A=None, E=None, y0=Y0):
    """Изотермическая кинетика: t (с), temp_c (°C).

    Либо задайте k (k0..k5), либо A/E (набор Аррениуса).
    """
    t = np.asarray(t, dtype=float)
    if k is None:
        if A is None or E is None:
            A, E = ARRHENIUS_SETS["set1"]["A"], ARRHENIUS_SETS["set1"]["E"]
        k = arrhenius_k(temp_c, A, E)
    sol = solve_ivp(lambda tt, y: _rhs(y, k), (t[0], t[-1]), y0,
                    t_eval=t, method="LSODA", rtol=1e-6, atol=1e-9)
    return _pack(sol.t, sol.y.T)


def simulate_profile(t, temp_profile_c, *, A=None, E=None, y0=Y0):
    """Неизотермическая кинетика при заданном профиле температуры T(t), °C."""
    t = np.asarray(t, dtype=float)
    T = np.asarray(temp_profile_c, dtype=float)
    if T.shape != t.shape:
        raise ValueError("t и temp_profile_c должны совпадать по длине")
    if A is None or E is None:
        A, E = ARRHENIUS_SETS["set1"]["A"], ARRHENIUS_SETS["set1"]["E"]

    def rhs(tt, y):
        Tc = float(np.interp(tt, t, T))
        return _rhs(y, arrhenius_k(Tc, A, E))

    sol = solve_ivp(rhs, (t[0], t[-1]), y0, t_eval=t, method="LSODA",
                    rtol=1e-6, atol=1e-9)
    return _pack(sol.t, sol.y.T)


def fit_constants(t, torque, y0=Y0, k0=None):
    """Подбор k0..k5 по кривой крутящего момента (нормировка min→0, /max).

    Возвращает (k, rmse). Модель: ξ_cross нормируется к максимуму.
    """
    from scipy.optimize import least_squares
    t = np.asarray(t, dtype=float)
    M = np.asarray(torque, dtype=float)
    M = M - np.min(M)
    for i in range(int(np.argmin(M))):
        M[i] = 0.0
    Mn = M / np.max(M)
    if k0 is None:
        k0 = K_FITTED_145

    def residual(logk):
        k = np.exp(logk)
        sol = simulate(t, 0.0, k=k, y0=y0)
        xi = sol["xi_cross"]
        xin = xi / np.max(xi)
        return xin - Mn

    res = least_squares(residual, np.log(k0), bounds=(np.log(1e-8), np.log(1e2)))
    k = np.exp(res.x)
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return k, rmse
