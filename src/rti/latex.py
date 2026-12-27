"""Латексы: устойчивость частиц, покрытие мылом, сепарация, вязкость, отложение геля и сушка.

Единицы СИ: диаметр d — м, потенциал — В, концентрация электролита c — моль/м³ (= ммоль/л).
Энергии взаимодействия двух частиц — в единицах kT.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import N_A, Boltzmann as KB, Planck as HP, elementary_charge as QE, epsilon_0 as E0, g as G0

RHO_R, RHO_S = 914.0, 1020.0      # каучук и серум, кг/м³ (Догадкин и др., 1981)
EPS_W = 78.4                      # вода, 25 °C


def volume_fraction(w, rho_p=RHO_R, rho_s=RHO_S):
    """Объёмная доля частиц по массовой доле каучука w."""
    w = np.asarray(w, float)
    return (w / rho_p) / (w / rho_p + (1 - w) / rho_s)


def particles_per_gram(w, d, rho_p=RHO_R):
    """Число частиц одного диаметра d в грамме латекса с массовой долей каучука w."""
    return 1e-3 * w / rho_p / (np.pi * d**3 / 6)


def debye(c, z=1, T=298.15):
    """Толщина двойного слоя, м, в симметричном z:z электролите."""
    return np.sqrt(EPS_W * E0 * KB * T / (2 * N_A * np.asarray(c, float) * (z * QE) ** 2))


def hamaker(n=1.519, eps=2.4, T=298.15, nu=3e15):
    """Константа Гамакера двух одинаковых тел в воде по Лифшицу (n, eps — тела), Дж."""
    nw = 1.333
    return (0.75 * KB * T * ((eps - EPS_W) / (eps + EPS_W)) ** 2
            + 3 * HP * nu / (16 * np.sqrt(2)) * (n**2 - nw**2) ** 2 / (n**2 + nw**2) ** 1.5)


def _repulsion(d, psi, c, z, T):
    gam = np.tanh(z * QE * psi / (4 * KB * T))
    return 64 * np.pi * (d / 2) * N_A * c * gam**2 * debye(c, z, T) ** 2      # множитель при exp(−κh), в kT


def dlvo(h, d, psi, c, z=1, A=None, T=298.15):
    """Энергия двух частиц диаметра d на расстоянии h (h ≪ d), в kT: двойной слой + притяжение."""
    A = hamaker(T=T) if A is None else A
    h = np.asarray(h, float)
    return _repulsion(d, psi, c, z, T) * np.exp(-h / debye(c, z, T)) - A * d / (24 * h) / (KB * T)


def barrier(d, psi, c, z=1, A=None, T=298.15):
    """Высота энергетического барьера, kT (ноль, если барьера нет)."""
    h = np.logspace(-10.5, -7, 4000)
    return max(float(np.max(dlvo(h, d, psi, c, z, A, T))), 0.0)


def ccc(psi, z=1, A=None, T=298.15):
    """Порог быстрой коагуляции, моль/м³: максимум энергии касается нуля при h = 1/κ."""
    A = hamaker(T=T) if A is None else A
    gam = np.tanh(z * QE * psi / (4 * KB * T))
    # 64π·kT·(d/2)·n·γ²/κ²·e⁻¹ = A·d·κ/24,  n/κ² = εkT/(2z²e²)
    kappa = 24 * 16 * np.pi * np.exp(-1) * EPS_W * E0 * (KB * T * gam) ** 2 / (A * (z * QE) ** 2)
    return kappa**2 * EPS_W * E0 * KB * T / (2 * N_A * (z * QE) ** 2)


def soap_demand(d, M=320.6, area=0.35e-18, rho_p=RHO_R):
    """Мыла на сплошной монослой, масс. ч. на 100 масс. ч. полимера (M — г/моль, area — м² на молекулу)."""
    return 100 * 6 / (rho_p * 1e3 * d) / (N_A * area) * M


def stokes(d, accel=G0, mu=1e-3, phi=0.0, drho=RHO_S - RHO_R):
    """Скорость всплывания, м/с, с поправкой Ричардсона–Заки на стеснённость (1 − φ)^4,65."""
    return drho * accel * np.asarray(d, float) ** 2 / (18 * mu) * (1 - phi) ** 4.65


def cut_diameter(gap, time, accel, mu=1e-3, phi=0.0, drho=RHO_S - RHO_R):
    """Диаметр частиц, которые за время time успевают пройти зазор gap."""
    return np.sqrt(gap / time / stokes(1.0, accel, mu, phi, drho))


def recovered(d, d_cut):
    """Доля частиц диаметра d, собранных при равномерном исходном распределении поперёк зазора."""
    return np.minimum((np.asarray(d, float) / d_cut) ** 2, 1.0)


def krieger(phi, phi_m, mu=1e-3, k=2.5):
    """Вязкость Кригера–Догерти, Па·с."""
    return mu * (1 - np.asarray(phi, float) / phi_m) ** (-k * phi_m)


def effective_phi(phi, d, shell):
    """Объёмная доля вместе со слоем толщиной shell, куда соседи не заходят."""
    return phi * (1 + 2 * shell / d) ** 3


def gel_thickness(t, D, ratio, supply=np.inf):
    """Толщина коагулянтного геля, м. ratio — концентрация электролита у формы к расходу
    на осаждение единицы объёма; supply — предел, при котором электролит на форме кончается, м."""
    return np.minimum(np.sqrt(2 * D * ratio * np.asarray(t, float)), supply)


def drying_time(L, water, perm, p):
    """Время сушки слоя L (м сухой резины) с одной стороны через растущую корку, с.
    water — кг воды на м³ резины, perm — кг·м/(м²·с·Па), p — перепад давления пара, Па."""
    return water * np.asarray(L, float) ** 2 / (2 * perm * p)
