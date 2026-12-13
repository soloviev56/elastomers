"""Молекулярная масса и молекулярно-массовое распределение (ММР).

Средние по дискретному набору фракций, распределение Шульца–Зимма
(гамма-распределение; при k = 1 — наиболее вероятное распределение Флори),
средневязкостная масса и универсальная калибровка ГПХ.

Параметризация Шульца–Зимма: массовая доля
    w(M) = α^(k+1) M^k exp(−αM) / Γ(k+1),
тогда M_n = k/α, M_w = (k+1)/α, M_z = (k+2)/α.
"""

import numpy as np
from scipy.special import gammaln


def moment_average(N, M, j):
    """Среднее M_j = Σ N_i M_i^j / Σ N_i M_i^(j−1): j = 1 — M_n, 2 — M_w, 3 — M_z.

    N — числа (или мольные доли) молекул, M — их молекулярные массы."""
    N = np.asarray(N, dtype=float)
    M = np.asarray(M, dtype=float)
    return float((N * M**j).sum() / (N * M ** (j - 1)).sum())


def averages(N, M):
    """(M_n, M_w, M_z) по числам молекул N фракций с массами M."""
    return tuple(moment_average(N, M, j) for j in (1, 2, 3))


def averages_from_mass(w, M):
    """(M_n, M_w, M_z) по массовым долям w фракций с массами M."""
    w = np.asarray(w, dtype=float)
    M = np.asarray(M, dtype=float)
    return averages(w / M, M)


def viscosity_average(w, M, a):
    """Средневязкостная масса M_v = (Σ w_i M_i^a / Σ w_i)^(1/a)."""
    w = np.asarray(w, dtype=float)
    M = np.asarray(M, dtype=float)
    return float(((w * M**a).sum() / w.sum()) ** (1.0 / a))


def schulz_zimm_w(M, Mn, k):
    """Массовая плотность распределения Шульца–Зимма с заданными M_n и k
    (M_w/M_n = (k+1)/k), 1/(г/моль)."""
    M = np.asarray(M, dtype=float)
    alpha = k / Mn
    logw = (k + 1) * np.log(alpha) + k * np.log(M) - alpha * M - gammaln(k + 1)
    return np.exp(logw)


def schulz_zimm_averages(Mn, k):
    """(M_n, M_w, M_z) распределения Шульца–Зимма."""
    return Mn, Mn * (k + 1) / k, Mn * (k + 2) / k


def schulz_zimm_mv(Mn, k, a):
    """Средневязкостная масса распределения Шульца–Зимма:
    M_v = [Γ(k+1+a)/Γ(k+1)]^(1/a) / α, α = k/M_n."""
    return float(np.exp((gammaln(k + 1 + a) - gammaln(k + 1)) / a) * Mn / k)


def universal_calibration(M_s, K_s, a_s, K_u, a_u):
    """Масса неизвестного полимера, выходящего при том же объёме удерживания,
    что и стандарт массы M_s: [η]M одинаково, K_u M_u^(a_u+1) = K_s M_s^(a_s+1)."""
    return float((K_s / K_u * M_s ** (a_s + 1)) ** (1.0 / (a_u + 1)))


def power_fit(x, y):
    """Показатель и множитель степенной зависимости y = C x^b (МНК в логарифмах)."""
    b, lnC = np.polyfit(np.log(x), np.log(y), 1)
    return float(b), float(np.exp(lnC))
