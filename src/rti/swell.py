"""Разбухание экструдата и неустойчивости течения: упругое восстановление по
Таннеру, нормальные напряжения по спектру релаксации, автоколебания расхода
«прилипание–скольжение». СИ: Па, м, с.
"""
from __future__ import annotations

import numpy as np


# --- разбухание ------------------------------------------------------------

def swell_ratio(S_R, die="round", offset=0.1):
    """Разбухание по Таннеру при обратимом сдвиге S_R = N₁/(2τ) на стенке.

    round — отношение диаметров, B = offset + (1 + S²/2)^(1/6);
    slit — отношение толщин широкой щели, B = offset + (1 + S²/3)^(1/4).
    """
    S2 = np.asarray(S_R, dtype=float) ** 2
    return offset + ((1 + S2 / 2) ** (1 / 6) if die == "round" else (1 + S2 / 3) ** (1 / 4))


def recoverable_shear(B, die="round", offset=0.1):
    """Обратимый сдвиг на стенке по измеренному разбуханию (обратная формула)."""
    b = np.asarray(B, dtype=float) - offset
    return np.sqrt(2 * (b**6 - 1)) if die == "round" else np.sqrt(3 * (b**4 - 1))


def wagner(rate, G, lam, k=0.18):
    """Напряжение сдвига и N₁ установившегося течения по спектру (G_i, λ_i).

    Память цепей ослаблена множителем exp(−k·γ) (модель Вагнера); k = 0 —
    «резиноподобная жидкость» Лоджа. Возвращает (τ, N₁)."""
    x = np.multiply.outer(np.asarray(rate, dtype=float), np.asarray(lam, dtype=float))
    G = np.asarray(G, dtype=float)
    return (G * x / (1 + k * x) ** 2).sum(-1), (2 * G * x**2 / (1 + k * x) ** 3).sum(-1)


def residence_time(L_D, rate_app):
    """Среднее время пребывания в капилляре: L/v̄ = 8(L/D)/γ̇_a."""
    return 8 * np.asarray(L_D, dtype=float) / rate_app


# --- неустойчивости --------------------------------------------------------

def ridge_spacing(rate_app, size, freq, area_swell=1.0, die="round"):
    """Шаг ряби на экструдате: скорость выхода / (частота · разбухание по площади).

    size — диаметр капилляра или высота щели."""
    v = rate_app * size / (8 if die == "round" else 6)
    return v / (freq * area_swell)


def stick_slip(Q, volume, beta, p_hi, p_lo, q_stick, q_slip, periods=4, dt=1e-3):
    """Автоколебания давления при постоянной подаче Q в сжимаемый объём.

    β·V·dp/dt = Q − q(p). Ветвь прилипания q_stick(p) действует, пока p < p_hi,
    ветвь скольжения q_slip(p) — пока p > p_lo. Возвращает (t, p, q)."""
    p, slip, n = p_lo, False, 0
    t, P, q = [0.0], [p], [q_stick(p)]
    while n < periods and len(t) < 10**6:
        out = q_slip(p) if slip else q_stick(p)
        p += (Q - out) / (beta * volume) * dt
        if not slip and p >= p_hi:
            slip = True
        elif slip and p <= p_lo:
            slip, n = False, n + 1
        t.append(t[-1] + dt); P.append(p); q.append(q_slip(p) if slip else q_stick(p))
    return np.array(t), np.array(P), np.array(q)
