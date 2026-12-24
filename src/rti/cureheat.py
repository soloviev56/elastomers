"""Совместный расчёт прогрева и вулканизации в одномерной постановке:
пластина, длинный цилиндр или шар.

Кинетика задана эквивалентным временем t_экв при опорной температуре и
основной кривой α = xⁿ/(1 + xⁿ), x = t_экв/t50 (Исаев–Денг). Нагрев по
программе (T_среды, h); h = inf означает идеальный контакт с формой.
Реверсия не учитывается. Единицы СИ, температура — °C.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import R as R_GAS, zero_Celsius
from scipy.linalg import solve_banded

SHAPES = {"plate": 0, "cylinder": 1, "sphere": 2}


def shift(T_c, T_ref_c, E):
    """Во сколько раз вулканизация при T_c быстрее, чем при T_ref_c."""
    T = np.asarray(T_c, dtype=float) + zero_Celsius
    return np.exp(-E / R_GAS * (1 / T - 1 / (T_ref_c + zero_Celsius)))


def equivalent_time(t, T_c, T_ref_c, E):
    """Эквивалентное время по записи температуры (правило трапеций), тот же
    размер, что у t; единицы времени те же."""
    t = np.asarray(t, dtype=float)
    k = shift(T_c, T_ref_c, E)
    return np.concatenate([[0.0], np.cumsum(np.diff(t) * (k[1:] + k[:-1]) / 2)])


def isayev_deng(x, n):
    """Степень вулканизации α = xⁿ/(1 + xⁿ), x = t/t50."""
    xn = np.asarray(x, dtype=float) ** n
    return xn / (1 + xn)


def sphere_center_ratio(Fo, terms=60):
    """Недогрев центра шара (T − T_пов)/(T₀ − T_пов) при постоянной
    температуре поверхности; Fo = a·t/R²."""
    n = np.arange(1, terms + 1)
    return float(2 * np.sum((-1.0) ** (n + 1) * np.exp(-(n * np.pi) ** 2 * Fo)))


def heat_and_cure(size, t_end, program, *, shape="plate", T0=20.0, k=0.285, rho=1120.0,
                  cp=1495.0, dH=0.0, T_ref=160.0, t50=240.0, n=3.9, E=1e5, cells=40, dt=2.0):
    """Прогрев и вулканизация детали.

    size — толщина пластины или диаметр цилиндра/шара, м; program(t) →
    (T_среды, h). dH — теплота вулканизации, Дж/кг. Возвращает dict:
    t; r (м, от центра; последний столбец — поверхность); T; teq (с, при
    T_ref); alpha — массивы [время × координата]; mean — среднее α по объёму.
    Конечные объёмы, неявная схема Эйлера."""
    m = SHAPES[shape]
    l = size / 2
    dr = l / cells
    face = np.arange(cells + 1) * dr
    r = (face[1:] + face[:-1]) / 2
    area = face**m
    vol = (face[1:] ** (m + 1) - face[:-1] ** (m + 1)) / (m + 1)
    g = k * area[1:-1] / dr                          # проводимости между ячейками
    cap = rho * cp * vol / dt

    steps = int(np.ceil(t_end / dt))
    T = np.full(cells, float(T0))
    teq = np.zeros(cells + 1)
    alpha = np.zeros(cells + 1)
    Ts = float(T0)
    out_T, out_e, out_a = [np.r_[T, Ts]], [teq.copy()], [alpha.copy()]
    for i in range(1, steps + 1):
        env, h = program(i * dt)
        inner = 2 * k / dr                           # от центра крайней ячейки до поверхности
        cond = inner if np.isinf(h) else 1 / (1 / inner + 1 / h)
        diag = cap.copy()
        diag[:-1] += g
        diag[1:] += g
        diag[-1] += cond * area[-1]
        rhs = cap * T
        if dH:
            x = teq[:-1] + dt * shift(T, T_ref, E)
            rhs += rho * dH * vol * (isayev_deng(x / t50, n) - alpha[:-1]) / dt
        rhs[-1] += cond * area[-1] * env
        band = np.zeros((3, cells))
        band[0, 1:] = -g
        band[1] = diag
        band[2, :-1] = -g
        T_old = np.r_[T, Ts]
        T = solve_banded((1, 1), band, rhs)
        Ts = env if np.isinf(h) else (inner * T[-1] + h * env) / (inner + h)
        now = np.r_[T, Ts]
        teq = teq + dt * (shift(T_old, T_ref, E) + shift(now, T_ref, E)) / 2
        alpha = isayev_deng(teq / t50, n)
        out_T.append(now)
        out_e.append(teq.copy())
        out_a.append(alpha.copy())
    A = np.array(out_a)
    return {"t": np.arange(steps + 1) * dt, "r": np.r_[r, l], "T": np.array(out_T),
            "teq": np.array(out_e), "alpha": A, "mean": A[:, :-1] @ vol / vol.sum()}
