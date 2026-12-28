"""Реологические уравнения состояния: объективные производные, модели
Максвелла, Уайта–Метцнера, Гизекуса и интегральные модели Лоджа и K-BKZ.

Ряд Максвелла: модули G_i и времена λ_i. σ — избыточное напряжение (с точностью
до давления). L_ij = ∂v_i/∂x_j: простой сдвиг — L_12 = γ̇, одноосное
растяжение — diag(ε̇, −ε̇/2, −ε̇/2).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import cumulative_trapezoid, solve_ivp


# --- Дифференциальные модели -----------------------------------------------------

def shear_L(rate):
    L = np.zeros((3, 3))
    L[0, 1] = rate
    return L


def extension_L(rate):
    return np.diag([1.0, -0.5, -0.5]) * rate


def objective_rate(dsdt, s, L, a=1.0):
    """Объективная производная: dσ/dt − (Wσ − σW) − a(Dσ + σD).

    a = 1 — верхнеконвективная, 0 — Яуманна, −1 — нижнеконвективная."""
    D, W = (L + L.T) / 2, (L - L.T) / 2
    return dsdt - (W @ s - s @ W) - a * (D @ s + s @ D)


def startup(L, G, lam, t, alpha=0.0):
    """Σσ_i(t) при внезапном пуске течения L; модель Гизекуса, α = 0 — Максвелл.

    Возвращает массив (len(t), 3, 3)."""
    t, L = np.asarray(t, dtype=float), np.asarray(L, dtype=float)
    D2, out = L + L.T, np.zeros((len(t), 3, 3))
    for g, l in zip(np.atleast_1d(G), np.atleast_1d(lam)):
        def rhs(_, y):                                      # y = σ/G
            s = y.reshape(3, 3)
            return (L @ s + s @ L.T - s / l - alpha / l * s @ s + D2).ravel()
        sol = solve_ivp(rhs, (0, t[-1]), np.zeros(9), t_eval=t, method="LSODA", rtol=1e-8, atol=1e-10)
        out += g * sol.y.T.reshape(-1, 3, 3)
    return out


def maxwell_extension(rate, G, lam):
    """Установившаяся продольная вязкость ряда Максвелла; ∞ при 2λ_max·ε̇ ≥ 1."""
    G, w = np.atleast_1d(G).astype(float), np.atleast_1d(lam) * float(rate)
    if np.any(2 * w >= 1):
        return np.inf
    return float(np.sum(G * np.atleast_1d(lam) * (2 / (1 - 2 * w) + 1 / (1 + w))))


# --- Интегральные модели ---------------------------------------------------------

def damping_exp(k):
    """h(I) = exp(−k·√(I − 3)) — Вагнер; в сдвиге √(I − 3) = γ."""
    return lambda I: np.exp(-k * np.sqrt(np.clip(I - 3, 0, None)))


def damping_rational(a=4 / 15):
    """h(I) = 1/(1 + a(I − 3)); a = 4/15 близко к модели Дои–Эдвардса в сдвиге."""
    return lambda I: 1 / (1 + a * np.clip(I - 3, 0, None))


def _kinematics(kind, e, beta):
    if kind == "shear":
        return e, 3 + e**2
    I1, I2 = np.exp(2 * e) + 2 * np.exp(-e), np.exp(-2 * e) + 2 * np.exp(e)
    return np.exp(2 * e) - np.exp(-e), beta * I1 + (1 - beta) * I2


def kbkz_startup(kind, rate, G, lam, t, h=None, beta=0.0, n=40000):
    """Пуск течения для σ = ∫m(s)h(I)B ds. h = None — модель Лоджа.

    kind = "shear": возвращает (τ, N₁); "extension": σ₁₁ − σ₂₂.
    В растяжении I = βI₁ + (1 − β)I₂."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    G, lam = np.atleast_1d(G).astype(float), np.atleast_1d(lam).astype(float)
    s = np.concatenate([[0.0], np.geomspace(1e-4 * min(lam.min(), t.min()), t.max(), n)])
    e = rate * s
    f, I = _kinematics(kind, e, beta)
    hh = np.ones_like(s) if h is None else h(I)
    decay = np.exp(-np.divide.outer(s, lam))
    m, Gs = decay @ (G / lam), decay @ G
    def stress(comp):
        y = hh * comp
        return np.interp(t, s, cumulative_trapezoid(m * y, s, initial=0) + Gs * y)
    return (stress(f), stress(f**2)) if kind == "shear" else stress(f)


def kbkz_steady_shear(rate, G, lam, h=None):
    """Установившийся сдвиг: (τ, N₁) для массива скоростей."""
    r = np.atleast_1d(np.asarray(rate, dtype=float))
    T = 40 * np.max(lam)
    out = np.array([[c[0] for c in kbkz_startup("shear", q, G, lam, [T], h)] for q in r])
    return out[:, 0], out[:, 1]


# --- Уайт–Метцнер ----------------------------------------------------------------

def white_metzner_N1(tau, G):
    """N₁ = 2τ²/G при λ(γ̇) = η(γ̇)/G."""
    return 2 * np.asarray(tau, dtype=float) ** 2 / G
