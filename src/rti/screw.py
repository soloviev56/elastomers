"""Теория экструзии: характеристики червяка и головки, рабочая точка, разогрев.

Развёрнутый канал неограниченной ширины, степенная жидкость τ = K·γ̇ⁿ,
продольное и поперечное течения связаны через вязкость. Боковые стенки
учтены ньютоновскими коэффициентами формы. Единицы — СИ, N — об/с.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root

from .extrusion import screw_geometry, shape_factor_drag, shape_factor_pressure

_X, _W = np.polynomial.legendre.leggauss(120)
_Y, _W = (_X + 1) / 2, _W / 2


def _solve(n, G, tan_theta, p):
    """Константы напряжений [c_z, p_x, c_x] из начального приближения p; None — нет сходимости."""
    def eqs(p):
        gz, gx, _ = _rates(n, G, p)
        return [_W @ gz - 1, _W @ gx - tan_theta, _W @ ((1 - _Y) * gx)]

    for method in ("hybr", "lm"):
        s = root(eqs, p, method=method, tol=1e-11)
        if np.abs(s.fun).max() < 1e-7:
            return s.x
    return None


def _rates(n, G, p):
    tz = G * (_Y - 0.5) + p[0]
    tx = p[1] * (_Y - 0.5) + p[2]
    mod = np.hypot(tz, tx) + 1e-300
    f = mod ** (1 / n - 1)
    return f * tz, f * tx, mod


def _outputs(n, G, p):
    gz, gx, mod = _rates(n, G, p)
    return float(1 - _W @ (_Y * gz)), float(_W @ (mod * np.hypot(gz, gx))), float(G / 2 + p[0])


@lru_cache(maxsize=64)
def _start(n, tan_theta):
    """Решение при G = 0: продолжение по n от ньютоновского."""
    p = np.array([1.0, 6 * tan_theta, tan_theta])
    for nn in np.append(np.arange(1.0, n, -0.05), n):
        p = _solve(nn, 0.0, tan_theta, p)
        if p is None:
            raise RuntimeError(f"нет сходимости: n={nn}")
    return p


def channel_flow(n, G, tan_theta=0.0):
    """Безразмерное течение в канале: u = v/V_z, y = 0…1, корпус при y = 1.

    G = H^(n+1)/(K·V_z^n)·dP/dz. Возвращает (q, e, s): q = Q/(V_z·H·W) (0,5 —
    вынужденный поток ньютоновской жидкости), e — диссипация в единицах
    K(V_z/H)^(n+1), s — продольное напряжение на корпусе в единицах K(V_z/H)^n."""
    p = _start(n, tan_theta)
    for g in np.linspace(0, G, max(2, int(abs(G) / 0.25) + 2))[1:]:
        p = _solve(n, g, tan_theta, p)
        if p is None:
            raise RuntimeError(f"нет сходимости: n={n}, G={g}")
    return _outputs(n, G, p)


@lru_cache(maxsize=64)
def _table(n, tan_theta, step=0.1):
    """Сплайны q(G) и e(G); таблица кончается там, где q ≤ −0,2 или q ≥ 1."""
    rows = []
    for sign in (1, -1):
        p, G = _start(n, tan_theta), 0.0
        while True:
            q, e, _ = _outputs(n, G, p)
            if G or sign > 0:
                rows.append((G, q, e))
            if not -0.2 < q < 1.0:
                break
            G = round(G + sign * step, 10)
            p = _solve(n, G, tan_theta, p)
            if p is None:
                raise RuntimeError(f"нет сходимости: n={n}, G={G}")
    g, q, e = np.array(sorted(rows)).T
    return g[0], g[-1], CubicSpline(g, q), CubicSpline(g, e)


@dataclass(frozen=True)
class Screw:
    """Зона дозирования: диаметр, шаг, ширина гребня, глубина, осевая длина, зазор, м."""
    D: float
    pitch: float
    flight: float
    H: float
    L: float
    gap: float = 0.0

    @property
    def theta(self):
        return float(screw_geometry(self.D, self.pitch, self.flight)[0])

    @property
    def W(self):
        return float(screw_geometry(self.D, self.pitch, self.flight)[1])

    @property
    def Z(self):
        """Длина развёрнутого канала."""
        return self.L / np.sin(self.theta)

    def Vz(self, N):
        return np.pi * self.D * N * np.cos(self.theta)

    def deeper(self, H):
        return replace(self, H=H)


def screw_flow(s, N, dP, K, n):
    """(Q, мощность диссипации в канале) при перепаде dP на длине зоны.

    Q = V_z·W·H·[q0·F_d − (q0 − q)·F_p], q0 = q при dP = 0."""
    Vz, t = s.Vz(N), np.tan(s.theta)
    G = s.H ** (n + 1) / (K * Vz**n) * dP / s.Z
    lo, hi, fq, fe = _table(n, t)
    if not lo <= G <= hi:
        raise ValueError("градиент давления вне таблицы: Q заметно меньше нуля или больше вдвое вынужденного")
    q0, q, e = float(fq(0.0)), float(fq(G)), float(fe(G))
    h = s.H / s.W
    Q = Vz * s.W * s.H * (q0 * shape_factor_drag(h) - (q0 - q) * shape_factor_pressure(h))
    return Q, e * K * (Vz / s.H) ** (n + 1) * s.W * s.H * s.Z


def max_pressure(s, N, K, n):
    """Давление при закрытом выходе (Q = 0)."""
    scale = K * s.Vz(N) ** n / s.H ** (n + 1) * s.Z
    top = _table(n, np.tan(s.theta))[1] * (1 - 1e-9)
    return brentq(lambda g: screw_flow(s, N, g * scale, K, n)[0], 0.0, top, xtol=1e-7) * scale


def newton_flow(s, N, dP, mu):
    """Расход ньютоновской жидкости по формуле Тадмора (10.3-25)."""
    h = s.H / s.W
    return (s.Vz(N) * s.W * s.H / 2 * shape_factor_drag(h)
            - s.W * s.H**3 / (12 * mu) * dP / s.Z * shape_factor_pressure(h))


# --- Головка ----------------------------------------------------------------------

def slit_flow(dP, W, h, L, K, n):
    """Расход степенной жидкости через широкую щель W×h длиной L."""
    m = 1 / n
    return W * h**2 / (2 * (m + 2)) * (h * np.asarray(dP, float) / (2 * L * K)) ** m


def slit_pressure(Q, W, h, L, K, n):
    """Перепад давления в щели при расходе Q (обратная к slit_flow)."""
    return 2 * L * K / h * (2 * (1 / n + 2) * np.asarray(Q, float) / (W * h**2)) ** n


def operating_point(s, N, die, K, n, K_die=None):
    """(Q, P) — пересечение характеристик червяка и щелевой головки die = (W, h, L)."""
    Kd = K if K_die is None else K_die
    hi = max_pressure(s, N, K, n)
    P = brentq(lambda p: screw_flow(s, N, p, K, n)[0] - slit_flow(p, *die, Kd, n),
               0.0, hi, xtol=1.0)
    return float(slit_flow(P, *die, Kd, n)), P


# --- Теплота ----------------------------------------------------------------------

def gap_power(s, N, K, n):
    """Мощность трения в зазоре над гребнем (простой сдвиг), Вт."""
    V = np.pi * s.D * N
    return K * (V / s.gap) ** n * V * s.flight * s.Z


def heated_run(s, N, die, K0, n, b, T0, rho=1150.0, cp=1700.0, alpha=0.0, Tb=None,
               Tref=100.0, steps=12):
    """Рабочая точка с разогревом вдоль зоны: K = K0·exp[−b(T − T_ref)].

    Зона делится на участки с постоянной температурой; alpha — коэффициент
    теплоотдачи к корпусу с температурой Tb, Вт/(м²·К). Возвращает словарь."""
    part = replace(s, L=s.L / steps)
    lo, hi = (x * (1 - 1e-9) for x in _table(n, np.tan(s.theta))[:2])

    def march(Q):
        T, P, E, Ts = T0, 0.0, 0.0, [T0]
        for _ in range(steps):
            K = K0 * np.exp(-b * (T - Tref))
            scale = K * s.Vz(N) ** n / s.H ** (n + 1) * part.Z
            g = brentq(lambda x: screw_flow(part, N, x * scale, K, n)[0] - Q, lo, hi, xtol=1e-8)
            e = screw_flow(part, N, g * scale, K, n)[1]
            if s.gap:
                e += gap_power(part, N, K, n)
            P += g * scale
            E += e
            cool = alpha * s.W * part.Z
            Teq = (Tb if Tb is not None else T) + (e / cool if cool else 0)
            T = T + e / (rho * cp * Q) if not cool else Teq + (T - Teq) * np.exp(-cool / (rho * cp * Q))
            Ts.append(T)
        return T, P, E, Ts

    def miss(Q):
        T, P, _, _ = march(Q)
        return P - slit_pressure(Q, *die, K0 * np.exp(-b * (T - Tref)), n)

    Qd = screw_flow(s, N, 0.0, K0, n)[0]
    Q = brentq(miss, 0.35 * Qd, 1.1 * Qd, xtol=1e-9)
    T, P, E, Ts = march(Q)
    return dict(Q=Q, G=Q * rho * 3600, T=T, P=P, power=E + P * Q, profile=np.array(Ts))
