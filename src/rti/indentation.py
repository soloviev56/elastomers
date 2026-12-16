"""Вдавливание жёсткого осесимметричного индентора в упругое полупространство
(задача Буссинеска; решения Герца и Снеддона) и пересчёт твёрдости по Шору A
в модуль Юнга.

Единицы: длины — мм, модули — МПа, силы — Н (МПа·мм² = Н). Трение на
контакте не учитывается, образец — бесконечно толстый. Для несжимаемой
резины (ν = 1/2) приведённый модуль E* = E/(1 − ν²) = 4E/3.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import g
from scipy.optimize import brentq


def reduced_modulus(E, nu=0.5):
    """Приведённый модуль E* = E/(1 − ν²)."""
    return E / (1 - nu**2)


# --- Решения для простых форм ----------------------------------------------

def flat_punch_force(h, a, E, nu=0.5):
    """Плоский цилиндрический штамп радиуса a (Буссинеск): F = 2E*·a·h."""
    return 2 * reduced_modulus(E, nu) * a * h


def sphere_force(h, R, E, nu=0.5):
    """Шар радиуса R (Герц): F = (4/3)E*·R^½·h^{3/2}; радиус контакта a = √(Rh)."""
    return 4 / 3 * reduced_modulus(E, nu) * np.sqrt(R) * h**1.5


def sphere_depth(F, R, E, nu=0.5):
    """Глубина вдавливания шара под силой F (обращение формулы Герца)."""
    return (3 * F / (4 * reduced_modulus(E, nu) * np.sqrt(R)))**(2 / 3)


def cone_force(h, half_angle, E, nu=0.5):
    """Острый конус с углом полураствора half_angle, рад (Снеддон):
    F = (2/π)E*·tg(half_angle)·h²."""
    return 2 / np.pi * reduced_modulus(E, nu) * np.tan(half_angle) * h**2


# --- Усечённый конус (индентор дюрометра Шора A) ---------------------------

def truncated_cone_depth(a, b, half_angle):
    """Глубина вдавливания усечённого конуса (плоский торец радиуса b, угол
    полураствора half_angle) при радиусе контакта a ≥ b:
    h = a·ctg(half_angle)·arccos(b/a) — по общей формуле Снеддона."""
    return a / np.tan(half_angle) * np.arccos(b / a)


def truncated_cone_force(a, b, half_angle, E, nu=0.5):
    """Сила при радиусе контакта a: F = E*·a²·ctg(half_angle)·[arccos c + c√(1 − c²)],
    c = b/a. При a → b переходит в формулу плоского штампа."""
    c = b / a
    return (reduced_modulus(E, nu) * a**2 / np.tan(half_angle)
            * (np.arccos(c) + c * np.sqrt(1 - c**2)))


def truncated_cone_contact_radius(h, b, half_angle):
    """Радиус контакта усечённого конуса при глубине h > 0."""
    return brentq(lambda a: truncated_cone_depth(a, b, half_angle) - h,
                  b * (1 + 1e-12), b + 1e3 * h + 10 * b)


def truncated_cone_stiffness(h, b, half_angle, nu=0.5):
    """F/E (Н/МПа = мм²) при глубине h для усечённого конуса."""
    a = truncated_cone_contact_radius(h, b, half_angle)
    return truncated_cone_force(a, b, half_angle, 1.0, nu)


# --- Дюрометр Шора A ---------------------------------------------------------

SHORE_A_TIP_RADIUS = 0.79 / 2        # мм, торец усечённого конуса
SHORE_A_HALF_ANGLE = np.radians(35 / 2)
SHORE_A_TRAVEL = 2.54                # мм, ход индентора от 100 до 0


def shore_a_depth(S):
    """Глубина вдавливания при показании S (0…100), мм: 2,54·(100 − S)/100."""
    return SHORE_A_TRAVEL * (100 - np.asarray(S, dtype=float)) / 100


def shore_a_spring_force(S):
    """Сила пружины дюрометра при показании S, Н: (56 + 7,62336·S) гс —
    числитель формулы Гента (0,55 Н при S = 0, 8,03 Н при S = 100)."""
    return (56 + 7.62336 * np.asarray(S, dtype=float)) * 1e-3 * g


def gent_modulus(S):
    """Формула Гента (1958): E, МПа, по твёрдости Шора A
    E = 0,0981(56 + 7,62336·S) / [0,137505(254 − 2,54·S)]."""
    S = np.asarray(S, dtype=float)
    return 0.0981 * (56 + 7.62336 * S) / (0.137505 * (254 - 2.54 * S))


def shore_a_from_gent(E):
    """Обращение формулы Гента: твёрдость Шора A по модулю E, МПа."""
    return brentq(lambda S: gent_modulus(S) - E, 0.0, 100 - 1e-9)


def shore_a_modulus_truncated_cone(S, nu=0.5):
    """E, МПа, из равенства силы пружины и силы упругого вдавливания
    усечённого конуса Шора A на глубину shore_a_depth(S)."""
    h = float(shore_a_depth(S))
    k = truncated_cone_stiffness(h, SHORE_A_TIP_RADIUS, SHORE_A_HALF_ANGLE, nu)
    return float(shore_a_spring_force(S)) / k


def qi_modulus(S):
    """Эмпирическая аппроксимация Qi, Joyce, Boyce (2003): lg E = 0,0235·S − 0,6403,
    E — МПа, S — Шор A (20 < S < 80)."""
    return 10 ** (0.0235 * np.asarray(S, dtype=float) - 0.6403)
