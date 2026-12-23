"""Адгезия: поверхностная энергия, работа адгезии, контакт шара, отслаивание, сдвиг.

Поверхностные энергии и работы адгезии — в мДж/м² (= мН/м), углы — в градусах;
в механических функциях — единицы СИ (Дж/м², Н/м, Па, м).
Поверхность задаётся парой (γ_d, γ_p) — дисперсионной и полярной составляющими.
"""

import numpy as np
from scipy import constants

# Составляющие поверхностного натяжения жидкостей при 20 °C, мН/м
WATER = (21.8, 51.0)
DIIODOMETHANE = (50.4, 0.4)


def adhesion_work(a, b):
    """Работа адгезии по Оуэнсу — Вендту: 2(√γdγd + √γpγp)."""
    return 2 * (np.sqrt(a[0] * b[0]) + np.sqrt(a[1] * b[1]))


def adhesion_work_wu(a, b):
    """Работа адгезии по Ву (среднее гармоническое)."""
    return sum(4 * x * y / (x + y) if x + y > 0 else 0.0 for x, y in zip(a, b))


def interfacial_tension(a, b, work=adhesion_work):
    """Межфазное натяжение из уравнения Дюпре: γ₁₂ = γ₁ + γ₂ − W."""
    return sum(a) + sum(b) - work(a, b)


def contact_angle(solid, liquid):
    """Краевой угол по Юнгу — Дюпре; 0 при полном смачивании."""
    c = adhesion_work(solid, liquid) / sum(liquid) - 1
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def solid_components(theta1, liq1, theta2, liq2):
    """(γ_d, γ_p) твёрдого тела по краевым углам двух жидкостей."""
    A = np.sqrt(np.array([liq1, liq2], dtype=float))
    rhs = [sum(l) * (1 + np.cos(np.radians(t))) / 2 for t, l in ((theta1, liq1), (theta2, liq2))]
    x = np.linalg.solve(A, rhs)
    if (x < 0).any():
        raise ValueError("отрицательный корень: пара жидкостей непригодна")
    return tuple(float(v) for v in x**2)


def spreading(solid, liquid):
    """Коэффициент растекания S = W_a − 2γ_ж."""
    return adhesion_work(solid, liquid) - 2 * sum(liquid)


def adhesion_work_in_medium(a, b, medium):
    """Работа разделения a|b в жидкости: γ₁₃ + γ₂₃ − γ₁₂."""
    return (interfacial_tension(a, medium) + interfacial_tension(b, medium)
            - interfacial_tension(a, b))


# --- Контакт шара (Джонсон — Кендалл — Робертс), СИ --------------------------

def jkr_radius(P, R, K, W):
    """Радиус контакта; K = (4/3)E*, P — сжимающая сила, W — работа адгезии."""
    p = 3 * np.pi * W * R
    disc = 2 * p * P + p**2
    if disc < 0:
        raise ValueError("сила отрыва превышена")
    return float(np.cbrt(R / K * (P + p + np.sqrt(disc))))


def jkr_pulloff(R, W):
    """Сила отрыва шара радиуса R: (3/2)πWR."""
    return 1.5 * np.pi * W * R


# --- Молекулярные оценки --------------------------------------------------------

def interface_width(chi, b):
    """Ширина границы несовместимых полимеров (Гельфанд — Тагами): 2b/√(6χ)."""
    return 2 * b / np.sqrt(6 * chi)


def lake_thomas(density, n_bonds, bond_energy=350e3):
    """Энергия разрыва цепей, пересекающих границу, Дж/м².

    density — цепей на м², n_bonds — связей в цепи между узлами,
    bond_energy — Дж/моль: перед разрывом нагружены все связи цепи."""
    return density * n_bonds * bond_energy / constants.N_A


# --- Отслаивание и сдвиг, СИ ---------------------------------------------------

def peel_energy(force, theta, E=np.inf, h=1.0):
    """Энергия отслаивания (Кендалл): f(1 − cos θ) + f²/(2Eh); f — сила на ширину, Н/м."""
    return force * (1 - np.cos(np.radians(theta))) + force**2 / (2 * E * h)


def peel_force(energy, theta, E=np.inf, h=1.0):
    """Сила отслаивания на единицу ширины при заданной энергии, Н/м."""
    c = 1 - np.cos(np.radians(theta))
    if np.isinf(E):
        return energy / c
    k = E * h
    return k * (np.sqrt(c**2 + 2 * energy / k) - c)


def lap_shear_concentration(L, G, t, E, h):
    """τ_max/τ_ср в нахлёсте (Фолькерсен): одинаковые листы E, h, слой G, t."""
    x = np.sqrt(2 * G / (E * h * t)) * L / 2
    return x / np.tanh(x)


def pullout_force(L, tau, r, R, G, E):
    """Сила выдёргивания нити радиуса r, заделанной на L в резину радиуса R."""
    beta = np.sqrt(2 * G / (E * r**2 * np.log(R / r)))
    return 2 * np.pi * r * tau * np.tanh(beta * L) / beta


def rate_for_energy(energy, G0, v0, n):
    """Скорость отслаивания из G = G₀[1 + (v/v₀)ⁿ]."""
    if energy <= G0:
        return 0.0
    return v0 * (energy / G0 - 1)**(1 / n)
