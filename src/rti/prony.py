"""Ряд Прони (обобщённая модель Максвелла) — дискретный спектр релаксации.

    G(t)  = G_e + Σ G_i exp(−t/τ_i),
    G'(ω) = G_e + Σ G_i ω²τ_i² / (1 + ω²τ_i²),
    G''(ω) =      Σ G_i ωτ_i / (1 + ω²τ_i²)

(Ferry J. D. Viscoelastic Properties of Polymers, 3rd ed., 1980, ch. 3,
eqs 3-17, 3-23, 3-24 для дискретного спектра). Функции годятся для любого
вида деформации: для растяжения вместо G подставляют E.

Подгонка ряда к динамическим данным — линейная задача относительно G_e и
G_i при заданных временах τ_i; неотрицательность обеспечивает NNLS.
Задача плохо обусловлена: набор (τ_i, G_i) не единствен, хотя G', G'' и
G(t) в пределах данных воспроизводятся хорошо.
"""

import numpy as np
from scipy.optimize import nnls


def _arrays(Gi, taui):
    Gi = np.atleast_1d(np.asarray(Gi, dtype=float))
    taui = np.atleast_1d(np.asarray(taui, dtype=float))
    if Gi.shape != taui.shape:
        raise ValueError("G_i и τ_i должны быть одинаковой длины")
    if np.any(taui <= 0):
        raise ValueError("времена релаксации должны быть положительны")
    return Gi, taui


def relaxation_modulus(t, Ge, Gi, taui):
    """G(t) ряда Прони."""
    Gi, taui = _arrays(Gi, taui)
    t = np.asarray(t, dtype=float)
    return Ge + np.sum(Gi * np.exp(-t[..., None] / taui), axis=-1)


def dynamic_moduli(omega, Ge, Gi, taui):
    """(G'(ω), G''(ω)) ряда Прони; ω — круговая частота, рад/с."""
    Gi, taui = _arrays(Gi, taui)
    wt = np.asarray(omega, dtype=float)[..., None] * taui
    storage = Ge + np.sum(Gi * wt**2 / (1 + wt**2), axis=-1)
    loss = np.sum(Gi * wt / (1 + wt**2), axis=-1)
    return storage, loss


def log_spaced_times(omega_min, omega_max, per_decade=1, margin=1.0):
    """Сетка времён релаксации, равномерная по lg τ, покрывающая интервал
    1/ω_max … 1/ω_min с запасом `margin` декад с каждой стороны."""
    lo = np.log10(1 / omega_max) - margin
    hi = np.log10(1 / omega_min) + margin
    n = int(round((hi - lo) * per_decade)) + 1
    return np.logspace(lo, hi, n)


def fit_dynamic(omega, storage, loss, taui, fit_Ge=True):
    """Неотрицательная подгонка G_e и G_i к G'(ω), G''(ω) при заданных τ_i.

    Невязки берутся относительными (каждое уравнение делится на измеренное
    значение), поэтому все частоты весят одинаково. Возвращает (G_e, G_i).
    """
    omega = np.asarray(omega, dtype=float)
    storage = np.asarray(storage, dtype=float)
    loss = np.asarray(loss, dtype=float)
    taui = np.atleast_1d(np.asarray(taui, dtype=float))
    wt = omega[:, None] * taui
    a_storage = wt**2 / (1 + wt**2)
    a_loss = wt / (1 + wt**2)
    if fit_Ge:
        a_storage = np.hstack([np.ones((omega.size, 1)), a_storage])
        a_loss = np.hstack([np.zeros((omega.size, 1)), a_loss])
    A = np.vstack([a_storage / storage[:, None], a_loss / loss[:, None]])
    b = np.ones(2 * omega.size)
    x, _ = nnls(A, b)
    if fit_Ge:
        return x[0], x[1:]
    return 0.0, x
