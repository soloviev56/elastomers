"""Литьё под давлением: разогрев в канале, заполнение щелевого гнезда, запас и цикл.

Смесь — степенная жидкость τ = K(T)·γ̇ⁿ, K = K0·exp[−b(T − Tref)].
Запас на подвулканизацию считается по долям: dD/dt = 1/t_s(T),
t_s(T) = t_s(Tref_s)·exp[E/R·(1/T − 1/Tref_s)]; порог D = 1.
Температуры — °C, остальное — СИ.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_banded

from .cureheat import shift


@dataclass
class Compound:
    K0: float = 1.0e5        # Па·сⁿ при Tref
    n: float = 0.25
    b: float = 0.012         # 1/К
    Tref: float = 100.0
    rho: float = 1150.0
    cp: float = 1700.0
    k: float = 0.29          # Вт/(м·К)
    ts: float = 64.8         # с, время до подвулканизации при Tcure
    Es: float = 117e3        # Дж/моль
    t90: float = 246.0       # с при Tcure
    Ev: float = 98.5e3
    Tcure: float = 170.0

    def K(self, T):
        return self.K0 * np.exp(-self.b * (np.asarray(T, dtype=float) - self.Tref))

    @property
    def rc(self):
        return self.rho * self.cp

    @property
    def a(self):
        return self.k / self.rc


def round_pressure(Q, R, L, K, n):
    """Перепад давления степенной жидкости в круглом канале, Па."""
    return 2 * K * L / R * ((3 * n + 1) / n * Q / (np.pi * R**3)) ** n


def adiabatic_pressure(p_iso, rc, b):
    """Истинный перепад при адиабатическом разогреве: (ρc/b)·ln(1 + b·p_iso/ρc)."""
    return rc / b * np.log1p(b * p_iso / rc)


def fill_slit(c, T0, Tw, L, H, t_fill, D0=0.0, nx=80, ny=30):
    """Заполнение щели длиной L и толщиной H с постоянным расходом.

    Перенос — полулагранжев, поперёк — неявная теплопроводность и
    диссипация, у фронта — «фонтан»: приходящий из середины поток
    перемешивается и ложится по всей толщине. Стенка имеет температуру Tw.
    Возвращает dict: x, y (м, от середины), T, D [x × y], P (Па, вход в
    конце заполнения), Pt (давление по времени)."""
    h, dx = H / 2, L / nx
    V = L / t_fill
    dt = dx / V
    dy = h / ny
    y = (np.arange(ny) + 0.5) * dy
    s = 1 / c.n
    T = np.full((nx, ny), float(T0))
    D = np.full((nx, ny), float(D0))
    Pt = np.zeros(nx)

    def velocity(row):
        """Профиль u/V, градиент давления и нагрев для столбца температур."""
        g = (y / c.K(row)) ** s                          # γ̇ при единичном градиенте
        # u(y) = ∫ от y до стенки
        u = (np.cumsum(g[::-1])[::-1] - g / 2) * dy
        m = u.mean()
        G = (V / m) ** c.n
        rate = g * V / m
        return u / m, G, G * y * rate

    def conduct(row, q):
        r = c.a * dt / dy**2
        ab = np.zeros((3, ny))
        ab[0, 1:] = -r
        ab[2, :-1] = -r
        ab[1] = 1 + 2 * r
        ab[1, 0] = 1 + r
        ab[1, -1] = 1 + 3 * r                            # стенка на расстоянии dy/2
        rhs = row + q * dt / c.rc
        rhs[-1] += 2 * r * Tw
        return solve_banded((1, 1), ab, rhs)

    for i in range(nx):                                  # фронт входит в ячейку i
        To, Do = T[:i].copy(), D[:i].copy()
        Us = np.array([velocity(r)[0] for r in To]) if i else np.zeros((0, ny))
        if i:
            xs = np.arange(-1, i)                        # −1 — вход
            for j in range(ny):
                Tj = np.concatenate([[T0], To[:, j]])
                Dj = np.concatenate([[D0], Do[:, j]])
                back = np.arange(i) - Us[:, j]
                f = PchipInterpolator(xs, np.column_stack([Tj, Dj]))   # без ложной диффузии
                T[:i, j], D[:i, j] = f(np.maximum(back, -1)).T
            w = np.clip(Us[-1] - 1, 0, None)             # догоняет фронт: приходит из ячейки i − u
            for new, old, start in ((T, To, T0), (D, Do, D0)):
                prev = old[-2] if i > 1 else np.full(ny, float(start))
                new[i] = w @ (old[-1] + (prev - old[-1]) * (Us[-1] - 1)) / w.sum()
        P = 0.0
        for q in range(i + 1):
            _, G, heat = velocity(T[q])
            T[q] = conduct(T[q], heat)
            P += G * dx
        D[: i + 1] += dt / (c.ts / shift(T[: i + 1], c.Tcure, c.Es))
        Pt[i] = P
    return dict(x=(np.arange(nx) + 0.5) * dx, y=y, T=T, D=D, P=float(Pt[-1]), Pt=Pt)


def cup(c, res, H):
    """Средняя по расходу температура в конце щели."""
    s = 1 / c.n
    y = res["y"]
    row = res["T"][-1]
    g = (y / c.K(row)) ** s
    u = np.cumsum(g[::-1])[::-1] - g / 2
    return float(u @ row / u.sum())


def cure_after(c, T, H, Tw, t_end, dt=1.0, X0=0.0):
    """Довулканизация слоя с профилем T(y): время, температура и t_экв/t90."""
    ny = len(T)
    dy = H / 2 / ny
    r = c.a * dt / dy**2
    ab = np.zeros((3, ny))
    ab[0, 1:] = -r
    ab[2, :-1] = -r
    ab[1] = 1 + 2 * r
    ab[1, 0] = 1 + r
    ab[1, -1] = 1 + 3 * r
    N = int(round(t_end / dt))
    row, X = np.array(T, dtype=float), np.full(ny, float(X0))
    Ts, Xs = [row], [X]
    for _ in range(N):
        rhs = row.copy()
        rhs[-1] += 2 * r * Tw
        new = solve_banded((1, 1), ab, rhs)
        X = X + dt * (shift(row, c.Tcure, c.Ev) + shift(new, c.Tcure, c.Ev)) / 2 / c.t90
        row = new
        Ts.append(row)
        Xs.append(X)
    return np.arange(N + 1) * dt, np.array(Ts), np.array(Xs)


def time_to_cure(t, X, target=1.0):
    """Время, когда самое недогретое место достигло target·t90."""
    m = X.min(axis=1)
    if m[-1] < target:
        return np.inf
    return float(np.interp(target, m, t))
