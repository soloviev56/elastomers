"""Механохимия: натяжение цепи в потоке, долговечность связи под силой,
кинетика механодеструкции и изменение ММР.

Единицы — СИ, молекулярные массы — г/моль.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

NA, R = 6.02214076e23, 8.314462618
ZETA_NR = 10 ** (-6.41) * 1e-3     # трение звена НК при 298 К, Н·с/м (Ферри, табл. 12-III)
WLF_NR = (298.0, 5.94, 151.6)      # T0, C1, C2 для НК (Ферри, табл. 11-II)
M_UNIT, L_UNIT = 68.12, 0.405e-9   # изопреновое звено: масса и длина вдоль цепи


def shift_nr(T):
    """Температурный сдвиг a_T натурального каучука (1 при 298 К); T — К."""
    T0, C1, C2 = WLF_NR
    d = np.asarray(T, float) - T0
    return 10 ** (-C1 * d / (C2 + d))


# --- Сила ------------------------------------------------------------------------

def mid_tension(M, rate, zeta=ZETA_NR, m=M_UNIT, b=L_UNIT):
    """Натяжение в середине вытянутой цепи, Н: F = ζ·ε̇·b·N²/8."""
    return zeta * np.asarray(rate, float) * b * (np.asarray(M, float) / m) ** 2 / 8


def mass_for_tension(F, rate, zeta=ZETA_NR, m=M_UNIT, b=L_UNIT):
    """Масса цепи, у которой натяжение в середине равно F."""
    return m * np.sqrt(8 * F / (zeta * np.asarray(rate, float) * b))


def mean_chain_force(stress, rho=920.0, m=M_UNIT, b=L_UNIT):
    """Средняя сила на цепь, если напряжение поровну несут все цепи, вытянутые вдоль силы, Н."""
    return np.asarray(stress, float) * m * 1e-3 / (rho * NA * b)


def bond_lifetime(F, T, U0=335e3, x=1e-10, tau0=1e-13):
    """Среднее время до разрыва связи под силой F, с: τ0·exp[(U0 − F·x·N_A)/RT]."""
    return tau0 * np.exp((U0 - np.asarray(F, float) * x * NA) / (R * T))


def breaking_force(t, T, U0=335e3, x=1e-10, tau0=1e-13):
    """Сила, при которой связь живёт в среднем время t, Н."""
    return (U0 - R * T * np.log(np.asarray(t, float) / tau0)) / (x * NA)


# --- Кинетика --------------------------------------------------------------------

def mean_mass(t, M0, Mlim, k):
    """M_n(t) при частоте разрыва цепи k(M − M_lim)/M_lim; k — с⁻¹ (или мин⁻¹):
    1/M_n приближается к 1/M_lim по экспоненте."""
    return 1 / (1 / Mlim - (1 / Mlim - 1 / M0) * np.exp(-k * np.asarray(t, float)))


def scissions(M0, M):
    """Число разрывов на грамм каучука, моль/г."""
    return 1 / np.asarray(M, float) - 1 / np.asarray(M0, float)


def degrade(M, w, t, Mlim=0.0, mode="middle", k=1.0):
    """Массовые доли w(t) на сетке M (геометрической, целое число шагов на удвоение).

    mode="middle" — цепь рвётся пополам с частотой k(M − M_lim)/M_lim при M > M_lim;
    mode="random" — в случайном месте с частотой k·M/M[-1].
    Возвращает массив (len(t), len(M)); масса сохраняется."""
    M, w = np.asarray(M, float), np.asarray(w, float)
    n = len(M)
    if mode == "middle":
        s = int(round(np.log(2) / np.log(M[1] / M[0])))
        if not np.isclose(M[s] / M[0], 2, rtol=1e-6):
            raise ValueError("на удвоение массы должно приходиться целое число шагов")
        rate = k * np.clip(M / Mlim - 1, 0, None)
        rate[:s] = 0
        A = np.diag(-rate) + np.diag(rate[s:], s)
    elif mode == "random":
        rate = k * M / M[-1]
        rate[0] = 0
        e = np.concatenate([[0], np.sqrt(M[1:] * M[:-1])])
        A = np.zeros((n, n))
        for j in range(1, n):
            ed = np.append(e[: j + 1], M[j])
            A[: j + 1, j] = rate[j] * np.diff(ed**2) / M[j] ** 2
            A[j, j] -= rate[j]
    else:
        raise ValueError(mode)
    sol = solve_ivp(lambda _, y: A @ y, (0, max(t)), w, t_eval=t, method="BDF",
                    jac=A, rtol=1e-7, atol=1e-11)
    return sol.y.T


def overall_rate(T, n=0.35, Tc=383.0, E=100e3):
    """Относительная скорость деструкции на воздухе (1 при 298 К): механическая часть
    ∝ напряжению a_T^n, окислительная — по Аррениусу; при Tc они равны.
    Возвращает (механическая, окислительная)."""
    T = np.asarray(T, float)
    mech = shift_nr(T) ** n
    ox = shift_nr(Tc) ** n * np.exp(-E / R * (1 / T - 1 / Tc))
    return mech, ox
