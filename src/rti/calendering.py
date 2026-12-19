"""Каландрование: течение в зазоре между валками и производительность.

Одномерная модель Гаскелла в смазочном приближении (Тадмор и Гогос, 1984,
разд. 10.5, ур. 10.5-1–10.5-32). Валки радиуса R вращаются навстречу с
окружной скоростью U, минимальный зазор 2H₀, зазор h = H₀(1 + ρ²),
ρ = x/√(2RH₀). Лист отрывается от валков при ρ = λ, где его толщина
2H₁ = 2H₀(1 + λ²) и расход на единицу ширины q = 2H₁U. Давление
отсчитывается от атмосферного и обращается в нуль в точке захвата ρ₂ < 0
и в точке отрыва λ.

Безразмерное давление p̃ для ньютоновской жидкости:
P = (3μU/4H₀)·√(R/2H₀)·p̃(ρ, λ); распорное усилие на единицу длины
валка F/W = (3μUR/4H₀)·g, g = ∫ p̃ dρ от ρ₂ до λ.

Для степенной жидкости τ = m·|γ̇|ⁿ⁻¹·γ̇ (s = 1/n)
dP/dρ = m·√(2R/H₀)·[(2+s)U/H₀]ⁿ·sign(ρ²−λ²)·|ρ²−λ²|ⁿ/(1+ρ²)^(1+2n).

Производительность каландра — по Осошнику и др. (2007, с. 255–256).
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def newton_pressure(rho, lam):
    """Безразмерное давление p̃(ρ, λ) ньютоновской жидкости (ур. 10.5-11, 10.5-13)."""
    rho = np.asarray(rho, dtype=float)
    l2 = lam**2
    C = (1 + 3 * l2) / (1 + l2) * lam - (1 - 3 * l2) * np.arctan(lam)
    return (rho**2 - 1 - 5 * l2 - 3 * l2 * rho**2) / (1 + rho**2) ** 2 * rho \
        + (1 - 3 * l2) * np.arctan(rho) + C


def newton_lambda(rho2):
    """Точка отрыва λ по точке захвата ρ₂ < 0 (условие p̃(ρ₂, λ) = 0).

    rho2 = -inf — неограниченный запас смеси перед зазором.
    """
    if np.isinf(rho2):
        # p̃(−∞) = −(1 − 3λ²)·π/2 + C(λ) = 0
        f = lambda lam: (1 + 3 * lam**2) / (1 + lam**2) * lam \
            - (1 - 3 * lam**2) * (np.arctan(lam) + np.pi / 2)
    else:
        f = lambda lam: newton_pressure(rho2, lam)
    return brentq(f, 1e-6, 0.6, xtol=1e-14)


def newton_force(lam, rho2):
    """g(λ) = ∫ p̃ dρ от ρ₂ до λ (безразмерное распорное усилие)."""
    return quad(lambda r: newton_pressure(r, lam), rho2, lam, limit=200)[0]


def power_gradient(rho, lam, n):
    """Безразмерный градиент давления степенной жидкости.

    Возвращает sign(ρ²−λ²)·|ρ²−λ²|ⁿ/(1+ρ²)^(1+2n); размерный множитель —
    m·√(2R/H₀)·[(2+1/n)U/H₀]ⁿ (функция power_scale).
    """
    d = rho**2 - lam**2
    return np.sign(d) * np.abs(d) ** n / (1 + rho**2) ** (1 + 2 * n)


def power_scale(m, n, U, R, H0):
    """Размерный множитель градиента давления степенной жидкости, Па."""
    return m * np.sqrt(2 * R / H0) * ((2 + 1 / n) * U / H0) ** n


def power_pressure(rho, lam, n):
    """Безразмерное давление степенной жидкости, P/power_scale, P(λ) = 0."""
    return -quad(lambda r: power_gradient(r, lam, n), rho, lam, limit=200)[0]


def power_lambda(rho2, n):
    """Точка отрыва λ для степенной жидкости при точке захвата ρ₂."""
    return brentq(lambda lam: power_pressure(rho2, lam, n), 1e-6, 0.9, xtol=1e-12)


def power_force(lam, rho2, n):
    """∫ P dρ / power_scale от ρ₂ до λ (интегрирование по частям: −∫ρ·dP)."""
    return quad(lambda r: -r * power_gradient(r, lam, n), rho2, lam, limit=200)[0]


def output_sheet(speed, width, thickness, rho, a=0.9, K=1.1):
    """Производительность каландра при листовании, кг/ч: G = 60·v·b·h·ρ·a·K.

    speed — окружная скорость выпускающего валка, м/мин; width, thickness —
    ширина и толщина листа, м; rho — плотность, кг/м³; a — коэффициент
    использования машинного времени; K — коэффициент опережения.
    """
    return 60.0 * speed * width * thickness * rho * a * K


def output_fabric(speed, a=0.9):
    """Производительность при обкладке и промазке ткани, м/ч: G = 60·v·a."""
    return 60.0 * speed * a
