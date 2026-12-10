"""Кинетика вулканизации: классическая и модифицированная модель Коррана.

Классическая модель Коррана (без реверсии) — только формирование сетки:

    α(t) = k·τ / (1 + k·τ),   τ = max(t − t_ind, 0)

Модификация с реверсией (термодеструкцией) — множитель 1/(1 + k2·τ):

    α(t) = (1 − exp(−k1·τ)) / (1 + k2·τ),   τ = max(t − t_ind, 0)

k2 = 0 даёт насыщающуюся кривую без спада; k2 > 0 описывает спад момента
(перевулканизация/реверсия), ярко выраженный при высоких температурах.

Время в калибровке (CALIBRATED) и во всех simulate_*/time_to_alpha — в МИНУТАХ
(по экспериментальным данным). При связке с 1D-теплопроводностью (heat,
время в секундах) переводите время в минуты.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

R_GAS = 8.314462618


def coran_cure_classical(t, t_ind, k):
    """Классическая модель Коррана (без реверсии): k·τ/(1+k·τ)."""
    tau = np.clip(np.asarray(t, dtype=float) - t_ind, 0.0, None)
    return k * tau / (1.0 + k * tau)


def coran_cure(t, t_ind, k1, k2):
    """Модифицированная модель Коррана с реверсией: (1−e^{−k1τ})/(1+k2τ)."""
    tau = np.clip(np.asarray(t, dtype=float) - t_ind, 0.0, None)
    return (1.0 - np.exp(-k1 * tau)) / (1.0 + k2 * tau)


def _normalize(torque):
    M = np.asarray(torque, dtype=float).copy()
    M = M - np.min(M)
    for i in range(int(np.argmin(M))):
        M[i] = 0.0
    return M / np.max(M)


def fit_coran(t, torque, t_ind_max=None, k1_max=10.0, k2_max=2.0,
              reversion=True):
    """Подбор параметров по реометрической кривой.

    reversion=True  — модифицированная модель (t_ind, k1, k2);
    reversion=False — классическая (t_ind, k); k2=0.

    Время в любых единицах (с/мин); k — обратные единицы.
    """
    t = np.asarray(t, dtype=float)
    Mn = _normalize(torque)
    Tm = float(np.max(t))
    if t_ind_max is None:
        t_ind_max = 0.5 * Tm

    if reversion:
        model = lambda tt, p: coran_cure(tt, *p)          # noqa: E731
        x0 = [0.1 * Tm, 0.2, 0.05]
        lb = [0.0, 1e-6, 0.0]
        ub = [t_ind_max, k1_max, k2_max]
        starts = np.linspace(0.5, 1.5, 7)
    else:
        model = lambda tt, p: coran_cure_classical(tt, *p)  # noqa: E731
        x0 = [0.1 * Tm, 0.2]
        lb = [0.0, 1e-6]
        ub = [t_ind_max, k1_max]
        starts = np.linspace(0.5, 1.5, 7)

    lb = np.array(lb, float)
    ub = np.array(ub, float)
    best = None
    for m in starts:
        x0s = np.clip(np.array(x0, float) * m, lb + 1e-9, ub - 1e-9)
        try:
            r = least_squares(lambda p: model(t, p) - Mn, x0s,
                              bounds=(lb, ub), max_nfev=4000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError("не удалось подобрать параметры Коррана")

    if reversion:
        t_ind, k1, k2 = (float(v) for v in best.x)
    else:
        t_ind, k1, k2 = float(best.x[0]), float(best.x[1]), 0.0
    rmse = float(np.sqrt(np.mean(best.fun ** 2)))
    return {"t_ind": t_ind, "k1": k1, "k2": k2, "rmse": rmse,
            "alpha": model(t, best.x), "target": Mn, "reversion": reversion}


def k1_arrhenius(temp_c, A, Ea):
    """Скорость k1 по Аррениусу: k1 = A·exp(−Ea/(R·T))."""
    T = np.asarray(temp_c, dtype=float) + 273.15
    return A * np.exp(-Ea / (R_GAS * T))


# --- Калибровка по трём температурам (см. scripts/analysis/calibrate_coran.py) ---
# k1(T)=A1·exp(−E1/(R·T)); k2(T)=A2·exp(−E2/(R·T)); t_ind(T)=C·exp(+Eind/(R·T)).
CALIBRATED = {
    "Y-05": {"A1": 9.455e06, "E1": 60463.0, "A2": 1.547e10, "E2": 104195.0,
             "C": 2.353e-14, "Eind": 115457.0},
    "B-0": {"A1": 7.492e10, "E1": 88529.0, "A2": 9.055e15, "E2": 147581.0,
            "C": 2.770e-13, "Eind": 108233.0},
    "Y-15": {"A1": 5.149e11, "E1": 95848.0, "A2": 1.160e13, "E2": 121359.0,
             "C": 3.320e-12, "Eind": 99996.0},
}


def _params_vec(temp_c, cal):
    """Векторизованные k1, k2, t_ind по массиву температур (°C)."""
    TK = np.asarray(temp_c, dtype=float) + 273.15
    k1 = cal["A1"] * np.exp(-cal["E1"] / (R_GAS * TK))
    k2 = cal["A2"] * np.exp(-cal["E2"] / (R_GAS * TK))
    tin = cal["C"] * np.exp(cal["Eind"] / (R_GAS * TK))
    return k1, k2, tin


def params_at_T(temp_c, cal):
    """k1, k2, t_ind при температуре temp_c (°C)."""
    k1, k2, tin = _params_vec(np.asarray(temp_c, float), cal)
    return float(k1), float(k2), float(tin)


def simulate_isothermal(t, temp_c, cal):
    """Изотермическая кривая по калибровке: α(t)."""
    k1, k2, tin = params_at_T(temp_c, cal)
    return coran_cure(t, tin, k1, k2)


def simulate_profile(t, temp_profile_c, cal):
    """Неизотермическая кривая α(t) по профилю T(t).

    Индукция: накопление 1/t_ind(T); когда интеграл достигает 1 — старт.
    Затем β=1−exp(−∫k1 dt), τ — время от старта, α=β/(1+k2·τ).
    При постоянной T совпадает с изотермической формулой.
    """
    from scipy.integrate import solve_ivp

    t = np.asarray(t, dtype=float)
    T = np.asarray(temp_profile_c, dtype=float)
    if T.shape != t.shape:
        raise ValueError("t и temp_profile_c должны совпадать по длине")

    tin = np.array([params_at_T(Tc, cal)[2] for Tc in T])
    inv = 1.0 / tin
    I = np.zeros_like(t)
    for i in range(1, t.size):
        I[i] = I[i - 1] + 0.5 * (inv[i] + inv[i - 1]) * (t[i] - t[i - 1])
    alpha = np.zeros_like(t)
    if I[-1] < 1.0:
        return alpha

    idx = int(np.argmax(I >= 1.0))
    t0 = float(t[idx])

    def rhs(tt, y):
        Tc = float(np.interp(tt, t, T))
        k1, _, _ = params_at_T(Tc, cal)
        return [k1 * (1.0 - y[0])]

    sol = solve_ivp(rhs, (t0, t[-1]), [0.0], t_eval=t[idx:],
                    method="LSODA", rtol=1e-7, atol=1e-10)
    for j, (tt, b) in enumerate(zip(sol.t, sol.y[0])):
        _, k2, _ = params_at_T(float(np.interp(tt, t, T)), cal)
        alpha[idx + j] = b / (1.0 + k2 * (tt - t0))
    return alpha


def coupled_slab(t_min, thickness, cal, *, a=1e-7, T_mold_c=150.0,
                 T_init_c=20.0, n_nodes=21, cp=1900.0, dH=0.0):
    """Связанный расчёт: 1D теплопроводность + Корран по узлам (время — минуты).

    a — температуропроводность, м^2/с; dH — теплота вулканизации, Дж/кг;
    cp — теплоёмкость, Дж/(кг·К). Возвращает t, x, T (°C), alpha по узлам.
    Границы — Дирихле (T_mold_c). Источник тепла q=(dH/cp)·dα/dt.
    """
    from scipy.integrate import solve_ivp

    t = np.asarray(t_min, dtype=float)
    N = int(n_nodes)
    if N < 3:
        raise ValueError("n_nodes >= 3")
    dx = thickness / (N - 1)
    a_min = a * 60.0                      # м^2/мин
    T_mold = float(T_mold_c)
    w = 0.02

    T0 = np.full(N, float(T_init_c))
    T0[0] = T0[-1] = T_mold
    y0 = np.concatenate([T0, np.zeros(N), np.zeros(N), np.zeros(N)])
    src = dH / cp

    def deriv(tt, y):
        T = y[:N]
        I = y[N:2 * N]
        K = y[2 * N:3 * N]
        tau = y[3 * N:4 * N]
        k1, k2, tin = _params_vec(T, cal)
        act = 0.5 * (1.0 + np.tanh((I - 1.0) / w))
        dI = 1.0 / tin
        dK = act * k1
        dtau = act
        beta = 1.0 - np.exp(-K)
        denom = 1.0 + k2 * tau
        dalpha = (act * k1 * np.exp(-K) * denom - beta * k2 * act) / denom ** 2
        dT = np.zeros(N)
        dT[1:-1] = (a_min * (T[:-2] - 2.0 * T[1:-1] + T[2:]) / dx ** 2
                    + src * dalpha[1:-1])
        return np.concatenate([dT, dI, dK, dtau])

    sol = solve_ivp(deriv, (t[0], t[-1]), y0, t_eval=t, method="LSODA",
                    rtol=1e-4, atol=1e-6)
    T = sol.y[:N, :]
    K = sol.y[2 * N:3 * N, :]
    tau = sol.y[3 * N:4 * N, :]
    _, k2, _ = _params_vec(T, cal)
    alpha = (1.0 - np.exp(-K)) / (1.0 + k2 * tau)
    return {"t": sol.t, "x": np.linspace(0.0, thickness, N),
            "T": T.T, "alpha": alpha.T}


def coupled_cylinder(t_min, radius, cal, *, a=1e-7, T_surface_c=150.0,
                     T_init_c=20.0, n_nodes=21, cp=1900.0, dH=0.0):
    """Связанный расчёт для цилиндра: радиальная 1D теплопроводность + Корран.

    Узел 0 — ось (симметрия), узел N-1 — поверхность (Дирихле T_surface_c).
    Возвращает t, r, T (°C), alpha по узлам.
    """
    from scipy.integrate import solve_ivp

    t = np.asarray(t_min, dtype=float)
    N = int(n_nodes)
    if N < 3:
        raise ValueError("n_nodes >= 3")
    dr = radius / (N - 1)
    a_min = a * 60.0
    Ts = float(T_surface_c)
    w = 0.02
    r = np.linspace(0.0, radius, N)

    T0 = np.full(N, float(T_init_c))
    T0[-1] = Ts
    y0 = np.concatenate([T0, np.zeros(N), np.zeros(N), np.zeros(N)])
    src = dH / cp

    def deriv(tt, y):
        T = y[:N]
        I = y[N:2 * N]
        K = y[2 * N:3 * N]
        tau = y[3 * N:4 * N]
        k1, k2, tin = _params_vec(T, cal)
        act = 0.5 * (1.0 + np.tanh((I - 1.0) / w))
        dI = 1.0 / tin
        dK = act * k1
        dtau = act
        beta = 1.0 - np.exp(-K)
        denom = 1.0 + k2 * tau
        dalpha = (act * k1 * np.exp(-K) * denom - beta * k2 * act) / denom ** 2
        dT = np.zeros(N)
        dT[0] = 4.0 * a_min * (T[1] - T[0]) / dr ** 2 + src * dalpha[0]
        for i in range(1, N - 1):
            lap = ((T[i - 1] - 2.0 * T[i] + T[i + 1]) / dr ** 2
                   + (1.0 / r[i]) * (T[i + 1] - T[i - 1]) / (2.0 * dr))
            dT[i] = a_min * lap + src * dalpha[i]
        dT[N - 1] = 0.0
        return np.concatenate([dT, dI, dK, dtau])

    sol = solve_ivp(deriv, (t[0], t[-1]), y0, t_eval=t, method="LSODA",
                    rtol=1e-4, atol=1e-6)
    T = sol.y[:N, :]
    K = sol.y[2 * N:3 * N, :]
    tau = sol.y[3 * N:4 * N, :]
    _, k2, _ = _params_vec(T, cal)
    alpha = (1.0 - np.exp(-K)) / (1.0 + k2 * tau)
    return {"t": sol.t, "r": r, "T": T.T, "alpha": alpha.T}


def time_to_alpha(t, alpha, target=0.9):
    """Время достижения target по кривой α(t) (первое пересечение)."""
    t = np.asarray(t, float)
    a = np.asarray(alpha, float)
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
