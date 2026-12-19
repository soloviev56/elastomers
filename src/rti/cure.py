"""Кинетика вулканизации и прогрев толстых изделий.

Модели:
  * n-й порядок:      dα/dt = k(T)·(1−α)^n
  * Камаль–Сурур:     dα/dt = (k1 + k2·α^m)·(1−α)^n
  * Аррениус:         k(T) = A·exp(−Ea/(R·T))

Прогрев: 1D нестационарная теплопроводность (пластина) с внутренним
тепловыделением от вулканизации q = ρ·ΔH·dα/dt.

Температуры на входе — °C, Ea — Дж/моль, толщина — м, теплофизика — СИ.
Параметры моделей передаются аргументами (не хардкодятся).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

R_GAS = 8.314462618  # Дж/(моль·К)


def _kelvin(temp_c):
    return np.asarray(temp_c, dtype=float) + 273.15


def arrhenius_rate(temp_c, A: float, Ea: float) -> float:
    """Константа скорости k = A·exp(−Ea/(R·T)), T в °C на входе."""
    return A * np.exp(-Ea / (R_GAS * _kelvin(temp_c)))


def cure_degree_isothermal(t, temp_c, A: float, Ea: float, n: float = 1.0):
    """Степень вулканизации при постоянной температуре (n-й порядок)."""
    k = arrhenius_rate(temp_c, A, Ea)
    t = np.asarray(t, dtype=float)
    if abs(n - 1.0) < 1e-9:
        a = 1.0 - np.exp(-k * t)
    else:
        base = 1.0 - (1.0 - n) * k * t
        base = np.clip(base, 0.0, None)
        a = 1.0 - base ** (1.0 / (1.0 - n))
    return np.clip(a, 0.0, 1.0)


def kamal_sourour_alpha(t_eval, temp_c, A1: float, E1: float,
                        A2: float, E2: float, m: float = 1.0,
                        n: float = 1.0, alpha0: float = 0.0):
    """Автокаталитическая модель Камаля–Сурура при постоянной температуре."""
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval.size == 0 or t_eval[-1] <= 0:
        return np.zeros_like(t_eval)
    k1 = float(arrhenius_rate(temp_c, A1, E1))
    k2 = float(arrhenius_rate(temp_c, A2, E2))

    def ode(t, y):
        a = min(max(y[0], 0.0), 1.0)
        return [(k1 + k2 * a ** m) * (1.0 - a) ** n]

    sol = solve_ivp(ode, (0.0, t_eval[-1]), [alpha0], t_eval=t_eval,
                    method="LSODA", rtol=1e-6, atol=1e-8)
    return np.clip(sol.y[0], 0.0, 1.0)


def scorch_time(temp_c, t_ref_s: float, Ea: float, T_ref_c: float) -> float:
    """Время подвулканизации по сдвигу Аррениуса относительно T_ref.

    t_s(T) = t_ref · exp( Ea/R · (1/T − 1/T_ref) ).
    """
    return t_ref_s * float(np.exp(Ea / R_GAS *
                                  (1.0 / _kelvin(temp_c) - 1.0 / _kelvin(T_ref_c))))


def cure_degree_noniso(t_eval, temp_profile_c, A: float, Ea: float, n: float = 1.0):
    """Степень вулканизации при заданном профиле температуры T(t)."""
    t_eval = np.asarray(t_eval, dtype=float)
    T = np.asarray(temp_profile_c, dtype=float)
    if T.shape != t_eval.shape:
        raise ValueError("t_eval и temp_profile_c должны совпадать по длине")
    if t_eval.size == 0:
        return np.array([])

    def T_at(t):
        return float(np.interp(t, t_eval, T))

    def ode(t, y):
        a = min(max(y[0], 0.0), 1.0)
        k = float(arrhenius_rate(T_at(t), A, Ea))
        return [k * (1.0 - a) ** n]

    sol = solve_ivp(ode, (t_eval[0], t_eval[-1]), [0.0], t_eval=t_eval,
                    method="LSODA", rtol=1e-6, atol=1e-8)
    return np.clip(sol.y[0], 0.0, 1.0)


def time_to_alpha(t, alpha, target: float = 0.9) -> float:
    """Время достижения заданной степени вулканизации (линейная интерполяция)."""
    t = np.asarray(t, dtype=float)
    a = np.asarray(alpha, dtype=float)
    idx = np.where(a >= target)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    a0, a1 = a[i - 1], a[i]
    if a1 <= a0:
        return float(t[i])
    return float(t[i - 1] + (target - a0) * (t[i] - t[i - 1]) / (a1 - a0))


def slab_temp_cure_profile(t_eval, thickness: float, n_nodes: int = 11,
                           T_mold_c: float = 150.0, T_init_c: float = 20.0,
                           A: float = 1e12, Ea: float = 90000.0, n: float = 1.0,
                           k: float = 0.3, rho: float = 1100.0,
                           cp: float = 1900.0, dH: float = 0.0) -> dict:
    """Прогрев и вулканизация пластины толщиной thickness (м).

    Граничные условия — Дирихле: обе поверхности при T_mold_c.
    Внутренний источник тепла q = (dH/cp)·dα/dt (ΔH в Дж/кг).

    Возвращает dict: t, x (м), T (°C, [n_t × n_nodes]), alpha ([n_t × n_nodes]).
    """
    t_eval = np.asarray(t_eval, dtype=float)
    if t_eval.size == 0 or t_eval[-1] <= 0:
        raise ValueError("t_eval должен быть непустым и с положительным концом")
    if n_nodes < 3:
        raise ValueError("n_nodes >= 3")
    if thickness <= 0:
        raise ValueError("thickness > 0")

    dx = thickness / (n_nodes - 1)
    a_th = k / (rho * cp)
    T_mold = float(T_mold_c)

    T0 = np.full(n_nodes, float(T_init_c))
    T0[0] = T0[-1] = T_mold
    y0 = np.concatenate([T0, np.zeros(n_nodes)])

    def deriv(t, y):
        T = y[:n_nodes]
        a = np.clip(y[n_nodes:], 0.0, 1.0)
        da = np.where(a < 1.0,
                      arrhenius_rate(T, A, Ea) * (1.0 - a) ** n,
                      0.0)
        dT = np.zeros(n_nodes)
        for i in range(1, n_nodes - 1):
            cond = a_th * (T[i - 1] - 2.0 * T[i] + T[i + 1]) / dx ** 2
            dT[i] = cond + (dH / cp) * da[i]
        # границы — Дирихле (T фиксирована, dT = 0)
        return np.concatenate([dT, da])

    sol = solve_ivp(deriv, (t_eval[0], t_eval[-1]), y0, t_eval=t_eval,
                    method="LSODA", rtol=1e-4, atol=1e-6)
    T_out = sol.y[:n_nodes, :].T            # [n_t × n_nodes]
    a_out = np.clip(sol.y[n_nodes:, :].T, 0.0, 1.0)
    x = np.linspace(0.0, thickness, n_nodes)
    return {"t": sol.t, "x": x, "T": T_out, "alpha": a_out}


# --- Аппроксимация реометрических кривых и параметры Аррениуса -------------

def reversion_degree(tau, k: float, kr: float):
    """Относительная густота сетки в схеме «предшественник → узел →
    разрушенный узел» (последовательные реакции первого порядка):
    x = k/(k − kr)·(e^{−kr·τ} − e^{−k·τ}), τ < 0 → 0; kr = 0 → 1 − e^{−kτ}."""
    tau = np.clip(np.asarray(tau, dtype=float), 0.0, None)
    if kr == 0:
        return 1.0 - np.exp(-k * tau)
    return k / (k - kr) * (np.exp(-kr * tau) - np.exp(-k * tau))


def kamal_sourour_iso(t, k1: float, k2: float, m: float, n: float):
    """Изотермическая модель Камала–Сурура с заданными k1, k2 (1/время):
    dα/dt = (k1 + k2·α^m)(1 − α)^n, α(0) = 0. t — неубывающий массив ≥ 0."""
    t = np.asarray(t, dtype=float)

    def ode(_, y):
        a = min(max(y[0], 0.0), 1.0)
        return [(k1 + k2 * a ** m) * (1.0 - a) ** n]

    sol = solve_ivp(ode, (0.0, float(t[-1])), [0.0], t_eval=t,
                    method="LSODA", rtol=1e-8, atol=1e-10)
    return np.clip(sol.y[0], 0.0, 1.0)


def coran_dis_time(k1: float, k2: float) -> float:
    """Время исчерпания ускорителя в схеме Корана (квазистационарное
    приближение): A/A0 = (k1·e^{−(k1−k2)t} − k2)/(k1 − k2) = 0 ⇒
    t_dis = ln(k1/k2)/(k1 − k2)."""
    return float(np.log(k1 / k2) / (k1 - k2))


def arrhenius_fit(temp_c, k, T_ref_c=None):
    """Линейная регрессия ln k = ln k_ref − (E/R)(1/T − 1/T_ref).

    Возвращает dict: E (Дж/моль), se_E, k_ref (при T_ref), lnA, se_lnA,
    corr — коэффициент корреляции оценок (ln k_ref, E), dof, r2.
    Без T_ref корреляция относится к паре (ln A, E).
    """
    T = _kelvin(temp_c)
    y = np.log(np.asarray(k, dtype=float))
    x = 1.0 / T - (0.0 if T_ref_c is None else 1.0 / _kelvin(T_ref_c))
    X = np.column_stack([np.ones_like(x), -x / R_GAS])
    beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - 2
    resid = y - X @ beta
    s2 = float(resid @ resid) / dof if dof > 0 else float("nan")
    cov = np.linalg.inv(X.T @ X) * s2
    se = np.sqrt(np.diag(cov))
    r2 = 1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    lnA = beta[0] if T_ref_c is None else beta[0] + beta[1] / (R_GAS * _kelvin(T_ref_c))
    return {"E": float(beta[1]), "se_E": float(se[1]), "ln_k0": float(beta[0]),
            "se_ln_k0": float(se[0]), "lnA": float(lnA),
            "corr": float(cov[0, 1] / (se[0] * se[1])), "dof": dof, "r2": r2}
