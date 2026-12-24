"""Саморазогрев резины при циклическом нагружении.

Стационарная и нестационарная теплопроводность с внутренним источником q(T):
пластина (n = 1), длинный цилиндр (n = 2), шар (n = 3) полуразмера R с
теплоотдачей h с поверхности, а также короткий цилиндр (двумерная задача).
Всё в СИ; температуры — в °C (входит только разность).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

SHAPES = {"plate": 1, "cylinder": 2, "sphere": 3}


# --- Источник ------------------------------------------------------------------

def heat_rate(f, loss_modulus, amplitude):
    """Мощность потерь q = π·f·E″·ε₀² (или π·f·G″·γ₀²), Вт/м³."""
    return np.pi * f * loss_modulus * np.asarray(amplitude, float) ** 2


def ulmer_loss(gamma, G_inf, G_max, dG_U, gamma_c, m):
    """G″(γ₀) по Краусу–Ульмеру:
    G″∞ + [2(G″max − G″∞)·x + ΔG″_U]/(x² + 1), x = (γ₀/γ_c)^m."""
    x = (np.asarray(gamma, float) / gamma_c) ** m
    return G_inf + (2 * (G_max - G_inf) * x + dG_U) / (x**2 + 1)


# --- Постоянный источник -------------------------------------------------------

def steady_rise(q, R, k, h=np.inf, shape="cylinder"):
    """(перегрев центра, перегрев поверхности) над средой при q = const:
    ΔT_c = qR²/(2nk) + qR/(nh), ΔT_s = qR/(nh)."""
    n = SHAPES[shape]
    surface = q * R / (n * h)
    return q * R**2 / (2 * n * k) + surface, surface


# --- Источник, зависящий от температуры ------------------------------------------

def _operator(n, N, R, k, h):
    """Конечные объёмы: K·T = V·q + g·T_среды. Узлы — в центрах слоёв."""
    faces = np.linspace(0, R, N + 1)
    r = (faces[1:] + faces[:-1]) / 2
    V = (faces[1:] ** n - faces[:-1] ** n) / n
    S = faces ** (n - 1)
    cond = k * S[1:-1] / np.diff(r)
    last = k * S[-1] / (R - r[-1])
    g = last if np.isinf(h) else 1 / (1 / last + 1 / (h * S[-1]))
    main = np.zeros(N)
    main[:-1] += cond
    main[1:] += cond
    main[-1] += g
    K = sparse.diags([-cond, main, -cond], [-1, 0, 1], format="csc")
    return r, V, K, g


def steady(q, R, k, h=np.inf, shape="cylinder", T_env=20.0, N=200, T_max=2000.0):
    """Стационарное поле при источнике q(T). Возвращает (r, T) или None,
    если стационарного режима нет (тепловой пробой)."""
    r, V, K, g = _operator(SHAPES[shape], N, R, k, h)
    T = np.full(N, float(T_env))
    for _ in range(200):
        eps = 1e-4
        q0 = q(T)
        dq = (q(T + eps) - q0) / eps
        rhs = V * q0 - K @ T
        rhs[-1] += g * T_env
        dT = spsolve(K - sparse.diags(V * dq, format="csc"), rhs)
        if np.any(dT < -1e-3 * (1 + np.abs(T))) and np.max(dq) > 0:
            return None                      # монотонный подъём снизу сорвался
        T = T + dT
        if T.max() > T_max or not np.all(np.isfinite(T)):
            return None
        if np.abs(dT).max() < 1e-8:
            return r, T
    return None


def transient(q, R, k, rho_c, t, h=np.inf, shape="cylinder", T_env=20.0, N=80,
              T_max=600.0):
    """Температура в центре и у поверхности в моменты t (неявная схема Эйлера,
    источник берётся с предыдущего шага). После T_max счёт прекращается (nan)."""
    r, V, K, g = _operator(SHAPES[shape], N, R, k, h)
    T = np.full(N, float(T_env))
    out = np.full((len(t), 2), np.nan)
    out[0] = T_env
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        A = K + sparse.diags(V * rho_c / dt, format="csc")
        b = V * (rho_c * T / dt + q(T))
        b[-1] += g * T_env
        T = spsolve(A.tocsc(), b)
        if T[0] > T_max:
            break
        out[i] = T[0], T[-1]
    return out


def critical_delta(shape="plate", Bi=np.inf):
    """Критический параметр Франк-Каменецкого δ = b·q₀R²/k для q = q₀·exp(bθ):
    при большем δ стационарного режима нет."""
    h = np.inf if np.isinf(Bi) else Bi

    def exists(delta):
        return steady(lambda T: delta * np.exp(T), 1.0, 1.0, h, shape, 0.0, N=300, T_max=50) is not None

    lo, hi = 1e-6, 8.0
    while hi - lo > 1e-4 * hi:
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if exists(mid) else (lo, mid)
    return (lo + hi) / 2


def size_for_rise(rise, q, k, h=np.inf, shape="plate"):
    """Полуразмер R, при котором перегрев центра равен rise (q = const)."""
    return brentq(lambda R: steady_rise(q, R, k, h, shape)[0] - rise, 1e-6, 10)


# --- Короткий цилиндр (образец флексометра) -----------------------------------------

def short_cylinder(q, radius, height, k, h_side, h_end, nr=40, nz=60):
    """Стационарный перегрев цилиндра при q = const, теплоотдача: боковая
    h_side, торцы h_end. Возвращает (r, z, поле ΔT[z, r])."""
    fr, fz = np.linspace(0, radius, nr + 1), np.linspace(0, height, nz + 1)
    r, z = (fr[1:] + fr[:-1]) / 2, (fz[1:] + fz[:-1]) / 2
    dr, dz = radius / nr, height / nz
    area = (fr[1:] ** 2 - fr[:-1] ** 2) / 2              # на радиан
    idx = np.arange(nr * nz).reshape(nz, nr)
    rows, cols, vals = [], [], []

    def link(a, b, g):
        for i, j, s in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
            rows.append(i.ravel()), cols.append(j.ravel()), vals.append(s * g.ravel())

    link(idx[:, :-1], idx[:, 1:], np.broadcast_to(k * fr[1:-1] * dz / dr, (nz, nr - 1)))
    link(idx[:-1], idx[1:], np.broadcast_to(k * area / dz, (nz - 1, nr)))
    side = radius * dz / (dr / 2 / k + 1 / h_side)
    end = area / (dz / 2 / k + 1 / h_end)
    for cells, g in ((idx[:, -1], np.full(nz, side)), (idx[0], end), (idx[-1], end)):
        rows.append(cells), cols.append(cells), vals.append(g)
    A = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))))
    b = np.broadcast_to(q * area * dz, (nz, nr)).ravel()
    return r, z, spsolve(A, b).reshape(nz, nr)
