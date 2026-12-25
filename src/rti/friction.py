"""Трение и износ резины: контакт Герца, гистерезисная и адгезионная составляющие,
температурная вспышка, частотный пересчёт для сцепления, износ по работе трения. СИ, если не сказано иное.
"""
from __future__ import annotations

import numpy as np

from .relaxation import wlf_log_aT


def hertz_radius(N, R, E, nu=0.5):
    """Радиус пятна контакта жёсткого шара радиуса R с резиной под силой N."""
    return (0.75 * N * R * (1 - nu**2) / E) ** (1 / 3)


def ploughing(N, R, E, alpha, nu=0.5):
    """Гистерезисный коэффициент трения шара по смазанной резине:
    доля alpha работы, которую передняя половина пятна вкладывает в резину."""
    return alpha * 3 / 16 * hertz_radius(N, R, E, nu) / R


def adhesive(N, R, E, tau, nu=0.5):
    """Адгезионный коэффициент трения гладкого шара: tau·πa²/N."""
    return tau * np.pi * hertz_radius(N, R, E, nu) ** 2 / N


def zener(omega, tau, E0, Einf, a):
    """Комплексный модуль дробной модели Зинера."""
    z = (1j * np.asarray(omega, float) * tau) ** a
    return (E0 + Einf * z) / (1 + z)


def sine_friction(E_complex, slope):
    """μ при скольжении по синусоиде с наибольшим наклоном slope под давлением,
    которого едва хватает для полного контакта: (slope/2)·sin δ."""
    return 0.5 * slope * np.sin(np.angle(E_complex))


def shear_stress(v, s0, v_star, c):
    """Напряжение сдвига в пятне контакта (Перссон, Сюй): гауссиана по lg v."""
    return s0 * np.exp(-c * np.log10(np.asarray(v, float) / v_star) ** 2)


def flash_rise(mu, sigma, v, d, k, D):
    """Разогрев пятна размером d при скорости v ≫ D/d; k — теплопроводность, D — температуропроводность."""
    return 1.6 * mu * sigma / k * np.sqrt(v * D * d)


def equivalent_temperature(T, f, f_lab, Tg, C1=17.44, C2=51.6):
    """Температура (°C), при которой на частоте f_lab резина ведёт себя как при T на частоте f."""
    lg = wlf_log_aT(T - Tg, C1, C2) + np.log10(f / f_lab)
    return Tg - C2 * lg / (C1 + lg)


def slip_wear(F, C, path, w):
    """Износ (м³) катящегося колеса с боковой силой F и жёсткостью увода C (Н/рад):
    работа трения F·(F/C)·path, w — м³/Дж."""
    return w * F**2 / C * path


def crack_wear(tau_ref, tau, beta):
    """Отношение износов при напряжениях трения tau и tau_ref, если рост трещины ∝ (энергия)^β, а энергия ∝ tau²."""
    return (np.asarray(tau, float) / tau_ref) ** (2 * beta)
