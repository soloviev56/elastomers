"""Зазор каландра: фрикция, мощность и нагрев смеси, прогиб валков и его компенсация.

Течение — одномерное, в смазочном приближении, изотермическое, степенная
жидкость τ = m·|γ̇|ⁿ⁻¹·γ̇. Скорости валков u1 и u2 могут различаться.
Обозначения как в rti.calendering: зазор 2h = 2H₀(1 + ρ²), ρ = x/√(2RH₀),
захват при ρ₂ < 0, отрыв при ρ = λ, где градиент давления равен нулю.

Валок — балка Тимошенко на двух опорах: шейки длиной a от опоры до бочки,
равномерная нагрузка q на длине бочки W.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.optimize import brentq

_ETA, _WT = np.polynomial.legendre.leggauss(60)


def _moments(theta, s):
    """∫φ dη и ∫ηφ dη по η ∈ (−1, 1) при τ/m = cosθ + η·sinθ, φ = sign·|·|ˢ."""
    t = np.cos(theta) + _ETA * np.sin(theta)
    f = np.sign(t) * np.abs(t) ** s
    return _WT @ f, _WT @ (f * _ETA)


def wall_stresses(shear, excess, n):
    """Напряжения на стенках щели, отнесённые к m: (среднее A, перепад B).

    shear = (u2 − u1)/h, excess = (u1 + u2 − q/h)/h, 1/с. Напряжение по
    толщине линейно: τ/m = A + B·η; градиент давления dP/dx = m·B/h.
    """
    s = 1.0 / n
    if shear == 0 and excess == 0:
        return 0.0, 0.0
    sg = 1.0 if shear >= 0 else -1.0
    target = np.arctan2(excess, sg * shear)              # от −π/2 до π/2
    if abs(abs(target) - np.pi / 2) < 1e-12:
        th = np.sign(target) * np.pi / 2
    else:
        g = lambda th: np.arctan2(*_moments(th, s)[::-1]) - target
        th = brentq(g, -np.pi / 2, np.pi / 2, xtol=1e-13)
    size = (np.hypot(shear, excess) / np.hypot(*_moments(th, s))) ** n
    return sg * size * np.cos(th), size * np.sin(th)


@dataclass
class Nip:
    lam: float          # точка отрыва
    rho: np.ndarray
    pressure: np.ndarray  # Па
    force: float        # распорное усилие, Н/м
    power: float        # мощность, Вт/м
    heating: float      # адиабатический разогрев × ρc, Дж/м³
    traction: tuple     # тяговые усилия на валках 1 и 2, Н/м


def _profile(lam, rho2, m, n, R, H0, u1, u2, N):
    rho = np.linspace(rho2, lam, N)
    h = H0 * (1 + rho**2)
    q = H0 * (1 + lam**2) * (u1 + u2)
    AB = np.array([wall_stresses((u2 - u1) / x, (u1 + u2 - q / x) / x, n) for x in h])
    dP = m * AB[:, 1] / h * np.sqrt(2 * R * H0)          # dP/dρ
    return rho, dP, AB, q


def solve_nip(m, n, R, H0, u1, u2=None, rho2=-3.0, N=401):
    """Решение для зазора: ищется λ, при котором P = 0 на захвате и отрыве."""
    u2 = u1 if u2 is None else u2
    def end(lam):
        rho, dP, _, _ = _profile(lam, rho2, m, n, R, H0, u1, u2, N)
        return trapezoid(dP, rho)
    lam = brentq(end, 1e-3, 0.95, xtol=1e-9)
    rho, dP, AB, q = _profile(lam, rho2, m, n, R, H0, u1, u2, N)
    P = cumulative_trapezoid(dP, rho, initial=0.0)
    dx = np.sqrt(2 * R * H0)
    F = trapezoid(P, rho) * dx
    t2 = m * trapezoid(AB[:, 0] + AB[:, 1], rho) * dx    # верхняя стенка
    t1 = -m * trapezoid(AB[:, 0] - AB[:, 1], rho) * dx   # нижняя стенка
    power = t1 * u1 + t2 * u2
    return Nip(lam, rho, P, F, power, power / q, (t1, t2))


def gap_for_sheet(H1, m, n, R, u1, u2=None, rho2=-3.0):
    """Полузазор, дающий лист полутолщиной H1 (λ от размеров не зависит)."""
    return H1 / (1 + solve_nip(m, n, R, H1, u1, u2, rho2).lam ** 2)


def roll_stiffness(D, d=0.0, E=2.1e11, nu=0.3, kappa=0.9):
    """Изгибная EI (Н·м²) и сдвиговая κGA (Н) жёсткость валка с каналом d."""
    return E * np.pi * (D**4 - d**4) / 64, kappa * E / (2 * (1 + nu)) * np.pi * (D**2 - d**2) / 4


def deflection(z, q, W, a, EI, GA):
    """Прогиб оси на расстоянии z от середины относительно края бочки, м.

    q — нагрузка, Н/м; изгиб: qW⁴/384EI·[5 + 24a/W − (6 + 24a/W)u² + u⁴],
    сдвиг: qW²/8κGA·(1 − u²), u = 2z/W.
    """
    u2 = (2 * np.asarray(z) / W) ** 2
    b = 24 * a / W
    return q * W**4 / (384 * EI) * (5 + b - (6 + b) * u2 + u2**2) + q * W**2 / (8 * GA) * (1 - u2)


def crossing_gap(z, end_offset, W, R):
    """Прибавка зазора при перекрещивании: конец бочки смещён на end_offset."""
    return np.sqrt((2 * R) ** 2 + (2 * np.asarray(z) / W * end_offset) ** 2) - 2 * R


def crossing_for(delta, R):
    """Смещение конца бочки, раскрывающее зазор на краю на delta."""
    return np.sqrt((2 * R + delta) ** 2 - (2 * R) ** 2)


def counterbend(z, moment, W, EI):
    """Выгиб оси под действием концевых моментов: M(W²/4 − z²)/2EI, м."""
    return moment * (W**2 / 4 - np.asarray(z) ** 2) / (2 * EI)
