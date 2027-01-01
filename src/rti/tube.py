"""Динамика цепей: модель Рауза, рептации, флуктуации длины трубки, звёзды.

M_e определена через модуль плато: G_N = ρRT/M_e. Шаг первичной цепи a связан
с размером отрезка M_e соотношением Дои–Эдвардса a² = 0,8·R²(M_e), поэтому
число шагов трубки Z = 1,25·M/M_e. Время τ_e — время Рауза одного шага.
"""

import numpy as np
from scipy import constants as const

STEPS_PER_ME = 1.25                     # Z·M_e/M
OVERSHOOT = 0.6                         # см. tube_survival


def rouse_modulus(x, modes=2000):
    """G(t)·M/(ρRT) модели Рауза; x = t/τ_R, τ_R — время переориентации цепи."""
    p = np.arange(1, modes + 1)
    return np.exp(-2 * np.multiply.outer(np.asarray(x, float), p**2)).sum(axis=-1)


def rouse_moduli(w, modes=20000):
    """(G′, G″)·M/(ρRT) при безразмерной частоте w = ωτ_R (скаляр или вектор)."""
    p2 = np.arange(1, modes + 1)**2
    y = np.multiply.outer(np.asarray(w, float), 1 / (2 * p2))
    return (y**2 / (1 + y**2)).sum(axis=-1), (y / (1 + y**2)).sum(axis=-1)


def rouse_time(M, zeta0, a, M0, T):
    """τ_R = ζ₀P²a²/(3π²k_BT), с: ζ₀ — трение звена (Н·с/м), a — длина на звено (м)."""
    return zeta0 * (np.asarray(M, float) / M0 * a)**2 / (3 * np.pi**2 * const.k * T)


def rouse_viscosity(M, zeta0, a, M0, rho):
    """η₀ = ρN_A a²ζ₀P/(36M₀), Па·с (ρ — кг/м³, молекулярные массы — г/моль)."""
    return rho * const.N_A * a**2 * zeta0 * (np.asarray(M, float) / M0) / (36 * M0 * 1e-3)


def reptation_mu(x, modes=401):
    """Доля исходной трубки, в которой цепь ещё находится; x = t/τ_d."""
    p = np.arange(1, modes, 2)
    return (8 / (np.pi * p)**2 * np.exp(-np.multiply.outer(np.asarray(x, float), p**2))).sum(axis=-1)


def reptation_time(Z, tau_e=1.0):
    """τ_d = 3Z³τ_e — время выхода из трубки постоянной длины."""
    return 3 * np.asarray(Z, float)**3 * tau_e


def tube_survival(Z, chains, rng, dt=1.0, t_max=None, moving=True,
                  overshoot=OVERSHOOT):
    """Моделирование выхода цепи из трубки: (t/τ_e, μ).

    Цепь Рауза скользит вдоль трубки из Z шагов. Положения её концов —
    сумма поступательного движения и мод; каждая мода — процесс
    Орнштейна–Уленбека, который продвигается на шаг dt (в τ_e) точно.
    Участок трубки потерян, как только его миновал конец цепи.
    Между отсчётами конец успевает забежать дальше, чем видно по отсчётам;
    поправка на каждый конец — overshoot·dt^¼ шагов трубки. Коэффициент
    подобран так, чтобы результат не зависел от dt (проверено в тестах).
    moving=False — длина цепи постоянна (чистая рептация).
    """
    t_max = t_max or 5 * reptation_time(Z)
    steps = int(np.ceil(t_max / dt))
    n = int(np.ceil(2 * Z / np.sqrt(dt))) if moving else 0
    p = np.arange(1, n + 1)
    amp = 2 * np.sqrt(Z / 6) / (np.pi * p)                     # вклад моды в положение конца, шаги a
    keep = np.exp(-dt * p**2 / Z**2)
    kick = amp * np.sqrt(1 - keep**2)
    even = np.where(p % 2 == 0, 1.0, -1.0)
    rest = 4 * Z / 6 / np.pi**2 * (np.pi**2 / 6 - (1 / p**2).sum()) if moving else 0.0
    shift = np.sqrt(2 * dt / (3 * np.pi**2 * Z))               # поступательное движение за шаг
    x = rng.standard_normal((chains, n)) * amp
    centre = np.zeros(chains)
    ends = lambda: ((x.sum(axis=1), x @ even) if moving else (0.0, 0.0))
    fast = lambda: rng.standard_normal((2, chains)) * np.sqrt(rest)     # моды быстрее шага
    f = fast(); s, e = ends()
    left, right = s + f[0], Z + e + f[1]                       # трубка в момент t = 0
    size = (right - left).mean()
    left, right = left.copy(), right.copy()
    lost = 2 * overshoot * dt**0.25 if moving else 0.0
    mu = np.empty(steps + 1); mu[0] = 1.0
    for i in range(1, steps + 1):
        centre += shift * rng.standard_normal(chains)
        if moving:
            x *= keep
            x += kick * rng.standard_normal((chains, n))
        f = fast(); s, e = ends()
        np.maximum(left, centre + s + f[0], out=left)
        np.minimum(right, Z + centre + e + f[1], out=right)
        mu[i] = np.clip(right - left - lost, 0, None).mean() / size
    return dt * np.arange(steps + 1), mu


def viscosity_factor(t, mu, Z, power=1):
    """∫μ^power dt, отнесённый к чистой рептации (π²/12)τ_d."""
    return np.trapezoid(mu**power, t) / (np.pi**2 / 12 * reptation_time(Z))


def star_barrier(s, arm, dilution=0.0):
    """U/k_BT при втягивании конца луча на долю s; arm = M_луча/M_e.

    dilution=0 — неподвижная трубка, U = (15/8)·arm·s²; dilution=1 — освободившиеся
    участки действуют как растворитель (Болл и Маклиш): (15/8)·arm·(s² − 2s³/3).
    """
    s = np.asarray(s, float)
    return 15 / 8 * arm * (s**2 - dilution * 2 * s**3 / 3)
