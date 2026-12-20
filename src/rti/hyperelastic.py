"""Гиперупругие потенциалы несжимаемой резины и напряжения в однородных
испытаниях (одноосное и равнодвухосное растяжение, чистый сдвиг).

Деформация задаётся кратностью λ в направлении 1; направление 3 свободно
от напряжений (σ₃ = 0), J = λ₁λ₂λ₃ = 1:
  UT — λ₂ = λ₃ = λ^(−1/2);  ET — λ₂ = λ, λ₃ = λ⁻²;  PS — λ₂ = 1, λ₃ = λ⁻¹.
Для потенциала W(I₁, I₂):  σ₁ − σ₃ = 2(λ₁² − λ₃²)(W₁ + λ₂²W₂), W_i = ∂W/∂I_i;
для потенциала Огдена:     σ₁ − σ₃ = Σ μ_n(λ₁^α_n − λ₃^α_n).
Возвращается условное (номинальное) напряжение P = σ₁/λ₁ в единицах констант.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

MODES = ("UT", "ET", "PS")


def stretches(lam, mode: str):
    """Главные кратности (λ₁, λ₂, λ₃) для вида испытания."""
    lam = np.asarray(lam, dtype=float)
    if mode == "UT":
        return lam, lam ** -0.5, lam ** -0.5
    if mode == "ET":
        return lam, lam, lam ** -2.0
    if mode == "PS":
        return lam, np.ones_like(lam), 1.0 / lam
    raise ValueError(f"неизвестный вид испытания: {mode}")


def invariants(lam, mode: str):
    l1, l2, l3 = stretches(lam, mode)
    I1 = l1**2 + l2**2 + l3**2
    I2 = (l1 * l2) ** 2 + (l2 * l3) ** 2 + (l3 * l1) ** 2
    return I1, I2


def _nominal_from_W(lam, mode, W1, W2):
    l1, l2, l3 = stretches(lam, mode)
    return 2.0 * (l1**2 - l3**2) * (W1 + l2**2 * W2) / l1


def neo_hooke(lam, mode, C1):
    """W = C₁(I₁ − 3); G = 2C₁."""
    return _nominal_from_W(lam, mode, C1, 0.0)


def mooney_rivlin(lam, mode, C1, C2):
    """W = C₁(I₁ − 3) + C₂(I₂ − 3); G = 2(C₁ + C₂)."""
    return _nominal_from_W(lam, mode, C1, C2)


def yeoh(lam, mode, C10, C20, C30):
    """W = C₁₀(I₁−3) + C₂₀(I₁−3)² + C₃₀(I₁−3)³; G = 2C₁₀."""
    I1, _ = invariants(lam, mode)
    x = I1 - 3.0
    return _nominal_from_W(lam, mode, C10 + 2 * C20 * x + 3 * C30 * x**2, 0.0)


def gent(lam, mode, G, Jm):
    """W = −(G/2)·J_m·ln(1 − (I₁−3)/J_m) (Gent, 1996); G — модуль сдвига."""
    I1, _ = invariants(lam, mode)
    return _nominal_from_W(lam, mode, 0.5 * G / (1.0 - (I1 - 3.0) / Jm), 0.0)


def ogden(lam, mode, mu, alpha):
    """W = Σ (μ_n/α_n)(λ₁^α_n + λ₂^α_n + λ₃^α_n − 3); G = ½Σ μ_n α_n."""
    l1, _, l3 = stretches(lam, mode)
    s = sum(m * (l1**a - l3**a) for m, a in zip(mu, alpha))
    return s / l1


def inverse_langevin(y):
    """Обратная функция Ланжевена L⁻¹(y), 0 ≤ y < 1 (численно)."""
    def L(x):
        return 1.0 / np.tanh(x) - 1.0 / x if x > 1e-8 else x / 3.0
    y = np.atleast_1d(np.asarray(y, dtype=float))
    out = np.empty_like(y)
    for i, v in enumerate(y):
        out[i] = 0.0 if v == 0 else brentq(lambda x: L(x) - v, 1e-10, 1e6)
    return out


def arruda_boyce(lam, mode, mu, N):
    """Восьмицепочечная модель (Arruda, Boyce, 1993):
    W₁ = (μ/6)·√N·L⁻¹(λ_ch/√N)/λ_ch, λ_ch = √(I₁/3), N — число сегментов цепи.
    Начальный модуль сдвига G = μ(1 + 3/(5N) + …); при N → ∞ — неогуковская."""
    I1, _ = invariants(lam, mode)
    lch = np.sqrt(np.asarray(I1, dtype=float) / 3.0)
    Linv = inverse_langevin(np.ravel(lch) / np.sqrt(N)).reshape(np.shape(lch))
    W1 = (mu / 6.0) * np.sqrt(N) * Linv / lch
    return _nominal_from_W(lam, mode, W1, 0.0)


def mooney_reduced_stress(lam, P):
    """Приведённое напряжение Муни P/(2(λ − λ⁻²)) при одноосном растяжении;
    для потенциала Муни–Ривлина равно C₁ + C₂/λ."""
    lam = np.asarray(lam, dtype=float)
    return np.asarray(P, dtype=float) / (2.0 * (lam - lam**-2))
