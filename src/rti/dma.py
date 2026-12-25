"""Динамические испытания резин: форм-факторы образцов, поправки на
податливость прибора и инерцию образца, резонанс и свободные колебания.

Жёсткость образца k* = b·G* (сдвиг) или b·E* (растяжение, изгиб); форм-фактор
b имеет размерность длины. СИ, малые деформации.
"""
from __future__ import annotations

import numpy as np

# Прогиб в точке приложения силы: k = c·E·w·d³/L³, L — весь свободный пролёт
BENDING = {"cantilever": 0.25, "guided": 1.0, "three-point": 4.0, "dual": 16.0}


# --- Форм-факторы ----------------------------------------------------------------

def b_sandwich(area, h):
    """Двойной сдвиг: две площадки area толщиной h."""
    return 2 * area / h


def b_tension(area, length):
    return area / length


def b_bending(width, d, length, scheme="dual"):
    """Чистый изгиб. Схемы: консоль (cantilever), консоль с зажатым вторым
    концом (guided), трёхточечный изгиб, два зажатых конца (dual)."""
    return BENDING[scheme] * width * d**3 / length**3


def shear_deflection(d, length, scheme="dual", E_over_G=3.0, kappa=5 / 6):
    """Отношение прогиба от сдвига к прогибу от изгиба (балка Тимошенко)."""
    per_length = {"cantilever": 1.0, "guided": 1.0, "three-point": 0.25, "dual": 0.25}[scheme]
    return BENDING[scheme] * per_length * E_over_G / kappa * (d / length) ** 2


# --- Поправки ---------------------------------------------------------------------

def with_frame(k, K):
    """Комплексная жёсткость, которую видит прибор с податливой рамой K."""
    return 1 / (1 / np.asarray(k, complex) + 1 / K)


def without_frame(k_measured, K):
    """Обратная поправка: жёсткость самого образца."""
    return 1 / (1 / np.asarray(k_measured, complex) - 1 / K)


def inertia_ratio(M, rho, h, f):
    """Кажущийся модуль / истинный для слоя толщиной h (сдвиг) или полосы
    длиной h (растяжение): κh·ctg κh, κ = ω√(ρ/M*). M — комплексный модуль."""
    x = 2 * np.pi * np.asarray(f, float) * h * np.sqrt(rho / np.asarray(M, complex))
    return x / np.tan(x)


def inertia_limit(M, rho, h, error=0.01):
    """Частота, на которой инерция образца занижает модуль на долю error."""
    return np.sqrt(3 * error * M / rho) / (2 * np.pi * h)


# --- Резонанс и свободные колебания -----------------------------------------------

def tan_from_width(f1, f2, f0, level=1 / np.sqrt(2)):
    """tg δ по ширине резонансной кривой на уровне level от максимума."""
    return (f2 - f1) / f0 / np.sqrt(1 / level**2 - 1)


def resonance_edges(tan_d, level=1 / np.sqrt(2)):
    """Частоты (в долях резонансной), где смещение равно level от максимума,
    при постоянных k′ и k″."""
    t = tan_d * np.sqrt(1 / level**2 - 1)
    if t >= 1:
        return np.nan, np.sqrt(1 + t)
    return np.sqrt(1 - t), np.sqrt(1 + t)


def tan_from_decrement(delta):
    """tg δ по логарифмическому декременту (вязкое трение)."""
    return delta / np.pi / (1 + (delta / (2 * np.pi)) ** 2)


# --- Модельная резина ---------------------------------------------------------------

def model_modulus(f, T, G_e, G_g, tau_g, alpha, T_g, c1=17.44, c2=51.6):
    """G* = G_e + (G_g − G_e)/(1 + (iωτ)^−α), τ(T) — по ВЛФ от T_g."""
    dT = np.maximum(np.asarray(T, float) - T_g, -0.6 * c2)
    tau = tau_g * 10 ** (-c1 * dT / (c2 + dT))
    return G_e + (G_g - G_e) / (1 + (2j * np.pi * f * tau) ** (-alpha))


# --- Число образцов -------------------------------------------------------------------

def samples_to_resolve(ratio, sd_lg, z_alpha=1.96, z_beta=0.842):
    """Сколько образцов каждой резины нужно, чтобы различить сроки в ratio раз
    (логнормальный разброс, значимость 5 %, мощность 80 %)."""
    return int(np.ceil(2 * ((z_alpha + z_beta) * sd_lg / np.log10(ratio)) ** 2))
