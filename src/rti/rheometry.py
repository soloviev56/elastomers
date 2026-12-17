"""Реометрия вулканизации: крутящий момент биконического ротора, обработка
реометрической кривой (M_L, M_H, t_s, t_cX, индекс скорости), пересчёт
времён по Аррениусу и модель кривой с прогревом образца.

Время — в минутах, температура на входе — °C, энергия активации — Дж/моль,
крутящий момент — в тех единицах, в которых передан (обычно дН·м).
"""
from __future__ import annotations

import numpy as np
from scipy import constants

R_GAS = constants.R


def _kelvin(temp_c):
    return np.asarray(temp_c, dtype=float) + 273.15


# --- Геометрия -------------------------------------------------------------

def biconical_strain(theta, alpha):
    """Амплитуда сдвига в зазоре биконического ротора: γ = tg θ / tg α
    (θ — угол поворота ротора, α — угол между образующей конуса и стенкой
    камеры, радианы); не зависит от радиуса."""
    return np.tan(theta) / np.tan(alpha)


def biconical_torque(G, theta, R, alpha):
    """Момент на биконическом роторе радиуса R (две конические поверхности):
    M = 2∫₀ᴿ 2πr²·τ dr = (4πR³/3)·G·γ. СИ: G — Па, R — м, M — Н·м."""
    return 4 * np.pi * R**3 / 3 * G * biconical_strain(theta, alpha)


# --- Обработка кривой ------------------------------------------------------

def _first_crossing(t, y, level):
    """Первое время, когда y достигает level (линейная интерполяция)."""
    idx = np.nonzero(y >= level)[0]
    if idx.size == 0:
        return float("nan")
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - y[i - 1]) * (t[i] - t[i - 1]) / (y[i] - y[i - 1]))


def cure_characteristics(t, M, rises=(1.0, 2.0), levels=(10, 50, 90)):
    """Характеристики реометрической кривой.

    M_L — минимум момента, M_H — максимум после минимума; t_s(x) — время
    подъёма на x единиц момента над M_L (после минимума); t_c(x) — время
    достижения M_L + x/100·(M_H − M_L); CRI = 100/(t_c90 − t_s2) (если
    t_s2 нет — по наименьшему из rises); максимальная скорость dM/dt и
    время, когда она достигается."""
    t = np.asarray(t, dtype=float)
    M = np.asarray(M, dtype=float)
    i_min = int(np.argmin(M))
    tt, MM = t[i_min:], M[i_min:]
    ML, MH = float(M[i_min]), float(MM.max())
    out = {"ML": ML, "MH": MH, "t_ML": float(t[i_min])}
    for x in rises:
        out[f"ts{x:g}"] = _first_crossing(tt, MM, ML + x)
    for x in levels:
        out[f"tc{x:g}"] = _first_crossing(tt, MM, ML + x / 100 * (MH - ML))
    ts_key = "ts2" if "ts2" in out else f"ts{min(rises):g}"
    if 90 in levels:
        out["CRI"] = 100.0 / (out["tc90"] - out[ts_key])
    rate = np.gradient(MM, tt)
    j = int(np.argmax(rate))
    out["max_rate"], out["t_max_rate"] = float(rate[j]), float(tt[j])
    return out


# --- Температурная зависимость ---------------------------------------------

def arrhenius_time(t_ref, T_ref_c, T_c, Ea):
    """Время при температуре T, если при T_ref оно t_ref (время ∝ 1/k)."""
    return t_ref * np.exp(Ea / R_GAS * (1 / _kelvin(T_c) - 1 / _kelvin(T_ref_c)))


def activation_energy(t1, T1_c, t2, T2_c):
    """Энергия активации по двум временам одного и того же события."""
    return R_GAS * np.log(t1 / t2) / (1 / _kelvin(T1_c) - 1 / _kelvin(T2_c))


def scorch_consumed(history, t_ref, T_ref_c, Ea):
    """Израсходованная доля запаса до подвулканизации по правилу аддитивности:
    Σ Δt_i / t_s(T_i), где t_s(T) пересчитывается по Аррениусу от t_ref при T_ref.

    history — последовательность пар (длительность, температура °C); единица
    времени та же, что у t_ref. Доля ≥ 1 означает подвулканизацию.
    """
    return float(sum(dt / arrhenius_time(t_ref, T_ref_c, T, Ea) for dt, T in history))


def k10(Ea, T_c):
    """Температурный коэффициент: во сколько раз сокращается время при
    нагреве от T до T + 10 K."""
    return float(np.exp(Ea / R_GAS * (1 / _kelvin(T_c) - 1 / _kelvin(np.asarray(T_c) + 10.0))))


# --- Модель кривой с прогревом ----------------------------------------------

def sample_temperature(t, T_die_c, T0_c, tau):
    """Прогрев образца в камере как звено первого порядка с постоянной τ (мин)."""
    t = np.asarray(t, dtype=float)
    return T_die_c - (T_die_c - T0_c) * np.exp(-t / tau)


def model_curve(t, T_c, *, T_ref_c, ti_ref, k_ref, Ea, ML_ref, MH_minus_ML, E_visc):
    """Модельная реометрическая кривая при температуре образца T(t).

    Индукционный период — правило аддитивности: подвулканизация наступает,
    когда ∫ dt/t_i(T) = 1; затем сшивание первого порядка dα/dt = k(T)(1 − α).
    t_i и k меняются с температурой по Аррениусу с одной энергией Ea.
    Момент M = M_L(T) + (M_H − M_L)·α, где вязкостная часть
    M_L(T) = ML_ref·exp(E_visc/R·(1/T − 1/T_ref)) падает с нагревом.
    Сетка t должна быть равномерной и частой (квадратура — трапеции)."""
    t = np.asarray(t, dtype=float)
    T = _kelvin(T_c) * np.ones_like(t)
    T_ref = float(_kelvin(T_ref_c))
    shift = np.exp(Ea / R_GAS * (1 / T - 1 / T_ref))      # t_i(T)/t_i(T_ref)
    dt = np.diff(t, prepend=t[0])
    inv_ti = 1 / (ti_ref * shift)
    clock = np.cumsum(0.5 * (inv_ti + np.r_[inv_ti[0], inv_ti[:-1]]) * dt)
    k = k_ref / shift
    started = clock >= 1.0
    k_int = np.cumsum(np.where(started, 0.5 * (k + np.r_[k[0], k[:-1]]) * dt, 0.0))
    alpha = np.where(started, 1 - np.exp(-k_int), 0.0)
    ML = ML_ref * np.exp(E_visc / R_GAS * (1 / T - 1 / T_ref))
    return ML + MH_minus_ML * alpha, alpha
