"""Кинетическая (термофлуктуационная) концепция прочности и теоретическая
прочность.

Энергии — в Дж/моль, структурный коэффициент γ — в м³/моль (γ на одну
связь, умноженный на N_A, так что γσ/RT безразмерно), напряжения — в Па,
время — в с, температура — в K.

- Уравнение Журкова: τ = τ₀·exp[(U₀ − γσ)/RT].
- Уравнение Бартенева для резин: τ = C·σ^(−b)·exp(U/RT).
- Критерий Бейли (линейное суммирование повреждений): ∫dt/τ(σ(t)) = 1.
- Слабое звено (Вейбулл): прочность падает с объёмом как V^(−1/m).
"""
from __future__ import annotations

import numpy as np
from scipy import constants
from scipy.integrate import quad
from scipy.optimize import brentq

R = constants.R
N_A = constants.N_A


# --- Уравнение Журкова --------------------------------------------------------

def zhurkov_lifetime(sigma, T, U0, gamma, tau0=1e-13):
    """Долговечность τ = τ₀·exp[(U₀ − γσ)/RT]."""
    return tau0 * np.exp((U0 - gamma * np.asarray(sigma)) / (R * np.asarray(T)))


def zhurkov_strength(tau, T, U0, gamma, tau0=1e-13):
    """Напряжение, выдерживаемое время τ: σ = [U₀ − RT·ln(τ/τ₀)]/γ."""
    return (U0 - R * np.asarray(T) * np.log(np.asarray(tau) / tau0)) / gamma


def zhurkov_fit(sigma, T, tau):
    """Параметры Журкова по опытам (σᵢ, Tᵢ, τᵢ) методом наименьших квадратов.

    ln τ = ln τ₀ + U₀·(1/RT) − γ·(σ/RT) линейно по 1/RT и σ/RT.
    Возвращает (U0, gamma, tau0).
    """
    sigma, T, tau = (np.asarray(a, float) for a in (sigma, T, tau))
    X = np.column_stack([np.ones_like(T), 1 / (R * T), -sigma / (R * T)])
    scale = np.abs(X).max(axis=0)                 # столбцы различаются на 10⁸
    coef, *_ = np.linalg.lstsq(X / scale, np.log(tau), rcond=None)
    ln_tau0, U0, gamma = coef / scale
    return U0, gamma, np.exp(ln_tau0)


def zhurkov_strength_stress_rate(rate, T, U0, gamma, tau0=1e-13):
    """Разрушающее напряжение при σ = σ̇·t по критерию Бейли (точно):
    σ_p = (RT/γ)·ln[1 + γσ̇τ₀·exp(U₀/RT)/RT]."""
    RT = R * np.asarray(T)
    return RT / gamma * np.log1p(gamma * np.asarray(rate) * tau0 * np.exp(U0 / RT) / RT)


# --- Уравнение Бартенева ------------------------------------------------------

def bartenev_lifetime(sigma, T, C, b, U):
    """Долговечность резины τ = C·σ^(−b)·exp(U/RT) (σ — в тех единицах, в
    которых задана C)."""
    return C * np.asarray(sigma, float) ** (-b) * np.exp(U / (R * np.asarray(T)))


def bartenev_strength(tau, T, C, b, U):
    """Обратная функция: σ, при котором долговечность равна τ."""
    return (C * np.exp(U / (R * np.asarray(T))) / np.asarray(tau)) ** (1 / b)


def bartenev_strength_strain_rate(E, eps_rate, T, C, b, U):
    """Прочность при растяжении с постоянной скоростью (σ = E·ε̇·t, линейная
    упругость) по критерию Бейли: σ_p = [(b+1)·C·e^{U/RT}·E·ε̇]^{1/(b+1)}."""
    B = C * np.exp(U / (R * np.asarray(T)))
    return ((b + 1) * B * E * np.asarray(eps_rate)) ** (1 / (b + 1))


# --- Критерий Бейли -------------------------------------------------------------

def bailey_failure_time(sigma_of_t, lifetime, t_max):
    """Время разрушения t_p при переменном напряжении: ∫₀^{t_p} dt/τ(σ(t)) = 1.

    sigma_of_t — функция времени, lifetime — функция напряжения τ(σ).
    Ищется на (0, t_max]; если повреждение к t_max меньше 1 — ValueError.
    """
    def damage(t):
        return quad(lambda s: 1 / lifetime(sigma_of_t(s)), 0, t, limit=200)[0]

    if damage(t_max) < 1:
        raise ValueError("за t_max образец не разрушается")
    return brentq(lambda t: damage(t) - 1, 1e-12 * t_max, t_max, rtol=1e-10)


# --- Теоретическая прочность ------------------------------------------------------

def morse_max_force(D, k):
    """Наибольшая сила, которую выдерживает связь с потенциалом Морзе
    U = D(1 − e^{−a(r−r₀)})², a = √(k/2D): F_max = aD/2 = √(kD/8).
    D — энергия на одну связь (Дж), k — силовая постоянная (Н/м)."""
    return np.sqrt(k * D / 8)


def force_constant_from_wavenumber(wavenumber_cm, reduced_mass_kg):
    """Силовая постоянная k = μ(2πc·ν̃)² по волновому числу ν̃ (см⁻¹)."""
    omega = 2 * np.pi * constants.c * wavenumber_cm * 100
    return reduced_mass_kg * omega**2


def strands_per_area(nu, r2):
    """Число отрезков сетки, пересекающих единицу площади произвольной плоскости
    недеформированной сетки: n·⟨|R_z|⟩ = νN_A·√(2⟨R²⟩/3π) (гауссовы отрезки,
    ν — моль/м³, r2 = ⟨R²⟩ — м²)."""
    return nu * N_A * np.sqrt(2 * r2 / (3 * np.pi))


# --- Масштабный эффект ---------------------------------------------------------------

def weibull_size_effect(sigma_ref, V_ref, V, m):
    """Медианная (и любая квантильная) прочность образца объёма V по закону
    слабого звена с распределением Вейбулла: σ(V) = σ_ref·(V_ref/V)^{1/m}."""
    return sigma_ref * (V_ref / np.asarray(V, float)) ** (1 / m)


def weibull_survival(sigma, sigma0, m, V=1.0, V0=1.0):
    """Вероятность того, что образец объёма V выдержит σ:
    P = exp[−(V/V0)(σ/σ0)^m]."""
    return np.exp(-(V / V0) * (np.asarray(sigma, float) / sigma0) ** m)
