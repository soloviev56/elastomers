"""Экструзия (шприцевание): производительность червячной машины и линии.

Вынужденный поток в развёрнутом канале червяка и коэффициенты формы
канала — по Тадмору и Гогосу (1984, разд. 10.3, ур. 10.3-5–10.3-27);
производительность по скорости выпуска профиля — по Осошнику и др.
(2007, с. 247).
"""
from __future__ import annotations

import numpy as np

_I = np.arange(1, 4001, 2)


def shape_factor_drag(h):
    """Коэффициент формы F_d вынужденного потока при h = H/W (ур. 10.3-26)."""
    return 16.0 / (np.pi**3 * h) * np.sum(np.tanh(_I * np.pi * h / 2) / _I**3)


def shape_factor_pressure(h):
    """Коэффициент формы F_p потока под давлением при h = H/W (ур. 10.3-27)."""
    return 1.0 - 192.0 * h / np.pi**5 * np.sum(np.tanh(_I * np.pi / (2 * h)) / _I**5)


def screw_geometry(D, pitch, flight):
    """Угол подъёма θ (рад) и ширина канала W однозаходного червяка.

    tg θ = L_s/(πD), W = L_s·cos θ − e; размеры в одних единицах.
    """
    theta = np.arctan(pitch / (np.pi * D))
    return theta, pitch * np.cos(theta) - flight


def drag_flow(D, pitch, flight, H, N, shape=True):
    """Вынужденный (максимальный, без противодавления) поток, м³/с.

    Q_d = V_bz·W·H·F_d/2, V_bz = πND·cos θ; D, pitch, flight, H — м;
    N — частота вращения, мин⁻¹. shape=False — без поправки F_d
    (течение между неограниченными пластинами).
    """
    theta, W = screw_geometry(D, pitch, flight)
    Vbz = np.pi * N / 60.0 * D * np.cos(theta)
    Fd = shape_factor_drag(H / W) if shape else 1.0
    return 0.5 * Vbz * W * H * Fd


def line_output(speed, area, rho, strands=1):
    """Производительность по выпуску профиля, кг/ч: G = 60·v·S·ρ·n.

    speed — м/мин; area — площадь сечения профиля, м²; rho — кг/м³;
    strands — число ручьёв головки.
    """
    return 60.0 * speed * area * rho * strands


def swell_ratio(mass_rate, length_rate, rho, die_area):
    """Разбухание по площади: масса погонной длины / (ρ·S_отв).

    mass_rate и length_rate — скорость выхода в г/мин и см/мин,
    rho — г/см³, die_area — площадь отверстия, см².
    """
    return mass_rate / length_rate / (rho * die_area)
