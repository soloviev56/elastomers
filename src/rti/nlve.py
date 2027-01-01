"""Нелинейная вязкоупругость при одноосном нагружении несжимаемого материала.

Две модели: разделимая (квазилинейная: Фанг, Симо) и двухсеточная
(Бергстрём–Бойс). Напряжения — условные (на исходное сечение), МПа.
"""

import numpy as np
from scipy.optimize import brentq


def eight_chain_true(lam, mu, lam_lock):
    """Истинное напряжение восьмицепной модели; при λ → 1 модуль сдвига — около mu.

    Обратная функция Ланжевена — по Коэну, L⁻¹(y) ≈ y(3 − y²)/(1 − y²).
    """
    lam = np.asarray(lam, float)
    y2 = (lam**2 + 2 / lam) / 3 / lam_lock**2
    y0 = 1 / lam_lock**2
    return mu * (3 - y2) / (1 - y2) * (1 - y0) / (3 - y0) * (lam**2 - 1 / lam)


def prony_log(per_decade, t_min, t_max):
    """Ряд Прони, у которого модуль падает на per_decade (доли) за декаду времени.

    Возвращает (g_i, tau_i): по два времени на декаду, g_∞ = 1 − Σg_i.
    """
    n = int(round(2 * np.log10(t_max / t_min))) + 1
    return np.full(n, per_decade / 2), np.geomspace(t_min, t_max, n)


def separable(t, elastic, g, tau):
    """σ(t) = ∫g(t − s)dσ_e(s), g(t) = 1 − Σg_i(1 − e^{−t/τ_i}).

    elastic — мгновенное упругое напряжение σ_e в моменты t (между ними —
    линейно). Возвращает (σ, Σ вязкоупругих вкладов q_i по столбцам).
    """
    g, tau = np.asarray(g, float), np.asarray(tau, float)
    q = np.zeros((len(t), len(g)))
    q[0] = g * elastic[0]
    for n in range(1, len(t)):
        h = (t[n] - t[n - 1]) / tau
        q[n] = np.exp(-h) * q[n - 1] - g * np.expm1(-h) / h * (elastic[n] - elastic[n - 1])
    return (1 - g.sum()) * np.asarray(elastic) + q.sum(axis=1), q


class TwoNetwork:
    """Бергстрём–Бойс: равновесная сетка A и релаксирующая сетка B параллельно.

    Обе — восьмицепные; модуль B равен s·mu. Течение сетки B:
    d(lnλ_v)/dt = rate·(λ̄_v − 1 + xi)^C·(|T_B|/mu)^m·sign T_B.
    """

    def __init__(self, mu, lam_lock, s, rate, m, C=-1.0, xi=0.01):
        self.mu, self.lock, self.s = mu, lam_lock, s
        self.rate, self.m, self.C, self.xi = rate, m, C, xi

    def true_b(self, lam, lam_v):
        return eight_chain_true(lam / lam_v, self.s * self.mu, self.lock)

    def flow(self, lam, lam_v):
        T = self.true_b(lam, lam_v)
        chain = np.sqrt((lam_v**2 + 2 / lam_v) / 3)
        return self.rate * (chain - 1 + self.xi)**self.C * np.abs(T / self.mu)**self.m * np.sign(T)

    def run(self, t, lam, log_v0=0.0):
        """λ(t) задана в точках t. Возвращает (σ, λ_v); неявная схема Эйлера.

        Корень всегда лежит между прежним λ_v и λ (там T_B = 0), поэтому
        счёт устойчив при любом шаге.
        """
        t, lam = np.asarray(t, float), np.asarray(lam, float)
        v = np.empty(len(t)); v[0] = log_v0
        for n in range(1, len(t)):
            h, old, end = t[n] - t[n - 1], v[n - 1], np.log(lam[n])
            f = lambda x: x - old - h * float(self.flow(lam[n], np.exp(x)))
            v[n] = brentq(f, old, end, xtol=1e-13) if abs(end - old) > 1e-13 else end
        lam_v = np.exp(v)
        return (eight_chain_true(lam, self.mu, self.lock) + self.true_b(lam, lam_v)) / lam, lam_v


def triangle(strain, rate, cycles=1, n=200):
    """(t, λ) циклов 0 → strain → 0 с постоянной скоростью |rate|, n точек на ветвь."""
    half = abs(strain) / rate
    t = np.linspace(0, 2 * half * cycles, 2 * n * cycles + 1)
    return t, 1 + strain * (1 - np.abs((t / half) % 2 - 1))


def hysteresis(lam, sigma):
    """Доля работы нагружения, потерянная за цикл (массивы одного цикла)."""
    top = int(np.argmax(np.abs(lam - lam[0])))
    load = np.trapezoid(sigma[:top + 1], lam[:top + 1])
    return np.trapezoid(sigma, lam) / load
