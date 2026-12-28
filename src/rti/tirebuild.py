"""Изготовление шин: форма и натяжение каркаса, формование, прогрев стенки, дисбаланс.

Углы нитей β — к окружному направлению (как в расчёте шин), в градусах; остальное — СИ.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import R as R_GAS, zero_Celsius


def cord_angle(beta0, stretch):
    """Угол нити после увеличения радиуса в stretch раз: cos β / r = const («пантограф»).
    Если нить уже легла по окружности и дальше растянуться не может — nan."""
    c = np.cos(np.radians(beta0)) * np.asarray(stretch, float)
    return np.degrees(np.arccos(np.where(c <= 1, c, np.nan)))


def lock_stretch(beta0):
    """Предельная вытяжка, при которой нити ложатся по окружности."""
    return 1 / np.cos(np.radians(beta0))


def gap_strain(stretch, pitch, cord):
    """Кратность растяжения резины между нитями радиального каркаса при формовании."""
    return (pitch * np.asarray(stretch, float) - cord) / (pitch - cord)


def carcass_profile(r_crown, r_wide, r_bead, beta_crown=90.0, n=4001):
    """Равновесный профиль сетчатой оболочки (без брекера): r и осевая координата z от короны, м.

    sin φ = (r² − r_w²) sin β / [(r_c² − r_w²) sin β_c], cos β = r cos β_c / r_c."""
    # подстановка r = r_c − u² снимает особенность у короны
    u = np.linspace(0, np.sqrt(r_crown - r_bead), n)
    r = r_crown - u**2
    s0 = np.sin(np.radians(beta_crown))
    sb = np.sqrt(1 - (r * np.cos(np.radians(beta_crown)) / r_crown) ** 2)
    sphi = (r**2 - r_wide**2) * sb / ((r_crown**2 - r_wide**2) * s0)
    if np.any(np.abs(sphi[1:]) >= 1):
        raise ValueError("профиль не доходит до борта: увеличьте r_bead или уменьшите r_wide")
    g = np.empty(n)
    g[1:] = 2 * u[1:] * sphi[1:] / np.sqrt(1 - sphi[1:] ** 2)
    g[0] = 2 * g[1] - g[2]
    z = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(u))])
    return r, z


def wide_radius(r_crown, r_bead, z_bead, beta_crown=90.0):
    """Радиус самого широкого места, при котором профиль приходит в борт с полушириной z_bead."""
    from scipy.optimize import brentq

    def miss(rw):
        try:
            return carcass_profile(r_crown, rw, r_bead, beta_crown)[1][-1] - z_bead
        except ValueError:
            return -1.0
    return brentq(miss, r_bead + 1e-4, r_crown - 1e-3, xtol=1e-7)


def crown_radius(r_crown, r_wide):
    """Радиус кривизны радиального каркаса у короны (без брекера), м."""
    return (r_crown**2 - r_wide**2) / (2 * r_crown)


def carcass_force(p, r_crown, r_wide):
    """Суммарное натяжение всех нитей радиального каркаса, Н: π p (r_c² − r_w²)."""
    return np.pi * p * (r_crown**2 - r_wide**2)


def bead_force(p, r_crown, r_wide, r_bead):
    """Растяжение бортового кольца радиальной шины от давления, Н."""
    s = (r_bead**2 - r_wide**2) / (r_crown**2 - r_wide**2)
    return carcass_force(p, r_crown, r_wide) / (2 * np.pi) * np.sqrt(1 - s**2)


def belt_force(p, r, width, r_curv=np.inf, N=0.0):
    """Растяжение брекера, Н: (p − N/r_curv)·r·width; N — меридиональное натяжение, Н/м."""
    return (p - N / r_curv) * r * width


def tra_load(K, p_kPa, S_mm, D_mm):
    """Нагрузка по формуле Tire & Rim Association, кг (давление — кПа, размеры — мм)."""
    return 6.075e-5 * K * p_kPa**0.7 * S_mm**1.1 * (D_mm + S_mm)


def imbalance_force(m_r, speed, r):
    """Центробежная сила от дисбаланса m_r (кг·м) на скорости speed, м/с."""
    return m_r * (speed / r) ** 2


def wall_cure(h, t_end, inner, outer, after=0.0, *, T0=30.0, a=1.3e-7, k=0.25, h_air=12.0,
              T_air=25.0, T_ref=155.0, E=1e5, cells=60, dt=1.0):
    """Прогрев стенки толщиной h. inner(t), outer(t) — температуры поверхностей, °C, время — с.
    После t_end — охлаждение на воздухе в течение after. Возвращает x, T в конце цикла,
    эквивалентное время при T_ref к концу цикла и к концу охлаждения, мин."""
    from scipy.linalg import solve_banded

    dx = h / cells
    m = a * dt / dx**2
    T = np.full(cells + 1, float(T0))
    eq = np.zeros(cells + 1)
    rate = lambda T: np.exp(-E / R_GAS * (1 / (T + zero_Celsius) - 1 / (T_ref + zero_Celsius)))
    bands = lambda ends, off: np.array([np.r_[0, off, np.full(cells - 1, -m)],
                                        np.r_[ends, np.full(cells - 1, 1 + 2 * m), ends],
                                        np.r_[np.full(cells - 1, -m), off, 0]])
    fixed, air = bands(1.0, 0.0), bands(1 + 2 * m * (1 + h_air * dx / k), -2 * m)
    out = {}
    for i in range(1, int(round((t_end + after) / dt)) + 1):
        t = i * dt
        old = rate(T)
        b = T.copy()
        if t <= t_end:
            b[0], b[-1] = inner(t), outer(t)
            T = solve_banded((1, 1), fixed, b)
        else:
            b[[0, -1]] += 2 * m * h_air * dx / k * T_air
            T = solve_banded((1, 1), air, b)
        eq += (old + rate(T)) / 2 * dt / 60
        if i == int(round(t_end / dt)):
            out = {"T": T.copy(), "press": eq.copy()}
    return {"x": np.linspace(0, h, cells + 1), "total": eq, **out}
