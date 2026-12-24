"""Кинетика радикальной и ионной полимеризации: стационарная концентрация радикалов,
скорость, длина кинетической цепи, степень полимеризации с передачей цепи
(уравнение Майо), расход регулятора, идеальная эмульсионная полимеризация
(Смит–Эварт, n̄ = 1/2).

Концентрации — моль/л, константы скорости — л/(моль·с) или с⁻¹, время — с.
Соглашение о константе обрыва: скорость исчезновения радикалов
R_t = 2 k_t [R·]² (как в гл. 2 книги Марка и др.).
"""
from __future__ import annotations

import numpy as np
from scipy import constants

R_GAS = constants.R
N_A = constants.N_A


def arrhenius(A, E, T):
    """k = A exp(−E/RT); E — Дж/моль, T — K."""
    return A * np.exp(-np.asarray(E, dtype=float) / (R_GAS * np.asarray(T, dtype=float)))


def steady_radicals(R_i, k_t):
    """Стационарная концентрация радикалов при R_i = 2 k_t [R·]²."""
    return np.sqrt(np.asarray(R_i, dtype=float) / (2 * k_t))


def rate(k_p, M, radicals):
    """Скорость полимеризации R_p = k_p [M][R·], моль/(л·с)."""
    return k_p * M * radicals


def kinetic_chain_length(k_p, M, R_i, k_t):
    """Длина кинетической цепи ν = R_p/R_i = k_p[M] / (2 (k_t R_i / 2)^½)."""
    return rate(k_p, M, steady_radicals(R_i, k_t)) / R_i


def xn_from_nu(nu, combination_fraction):
    """Среднечисловая степень полимеризации без передачи цепи: X_n = 2ν/(2 − δ_c),
    δ_c — доля актов обрыва рекомбинацией (1 — только рекомбинация, X_n = 2ν)."""
    return 2 * np.asarray(nu, dtype=float) / (2 - combination_fraction)


def mayo(xn0, C_S, S_over_M):
    """Уравнение Майо: 1/X_n = 1/X_n0 + C_S [S]/[M]."""
    return 1.0 / (1.0 / xn0 + C_S * np.asarray(S_over_M, dtype=float))


def regulator_left(conversion, C_S):
    """Доля оставшегося регулятора при конверсии мономера x:
    d ln[S]/d ln[M] = C_S ⇒ [S]/[S]₀ = (1 − x)^C_S."""
    return (1 - np.asarray(conversion, dtype=float)) ** C_S


def smith_ewart_radicals(N_particles, n_bar=0.5):
    """Эффективная концентрация радикалов в идеальной эмульсионной системе:
    n̄ N / N_A, моль на литр (N — число частиц в литре)."""
    return n_bar * np.asarray(N_particles, dtype=float) / N_A


def smith_ewart_xn(k_p, M_particle, R_i, N_particles):
    """Длина цепи в идеальной эмульсионной полимеризации: цепь растёт, пока в
    частицу не войдёт следующий радикал; частота входа ρ = R_i N_A / N."""
    rho = np.asarray(R_i, dtype=float) * N_A / N_particles
    return k_p * M_particle / rho


def chain_lengths_mc(p, n_chains, rng, combination=False):
    """Длины цепей при постоянной вероятности роста p (обрыв
    диспропорционированием/передачей — геометрическое распределение);
    при combination=True цепи попарно соединяются рекомбинацией."""
    x = rng.geometric(1 - p, size=(2 * n_chains if combination else n_chains))
    if combination:
        x = x[:n_chains] + x[n_chains:]
    return x


def averages(x):
    """Среднечисловая и среднемассовая длины по набору цепей."""
    x = np.asarray(x, dtype=float)
    return x.mean(), (x ** 2).sum() / x.sum()


# --- Сополимеризация (концевая модель Майо–Льюиса) ----------------------------
#
# f1 — мольная доля мономера 1 в смеси мономеров, F1 — мгновенная мольная
# доля звеньев 1 в образующемся сополимере; r1 = k11/k12, r2 = k22/k21.

def instant_composition(f1, r1, r2):
    """Уравнение Майо–Льюиса: F1 = (r1 f1² + f1 f2)/(r1 f1² + 2 f1 f2 + r2 f2²)."""
    f1 = np.asarray(f1, dtype=float)
    f2 = 1 - f1
    return (r1 * f1**2 + f1 * f2) / (r1 * f1**2 + 2 * f1 * f2 + r2 * f2**2)


def azeotrope(r1, r2):
    """Азеотропный состав f1 = (1 − r2)/(2 − r1 − r2); None, если его нет
    (r1 и r2 должны быть оба меньше или оба больше 1)."""
    if (r1 - 1) * (r2 - 1) <= 0:
        return None
    return (1 - r2) / (2 - r1 - r2)


def composition_drift(f10, r1, r2, conversions):
    """Дрейф состава при периодической сополимеризации (уравнение Скейста
    dX/df1 = (1 − X)/(F1 − f1)): возвращает массивы f1(X), мгновенного F1(X)
    и среднего (накопленного) состава сополимера F̄1(X) для заданных мольных
    конверсий X (0 ≤ X < 1)."""
    from scipy.integrate import solve_ivp
    X = np.asarray(conversions, dtype=float)

    def rhs(x, y):                       # df1/dX = (f1 − F1)/(1 − X)
        f1 = y[0]
        return [(f1 - instant_composition(f1, r1, r2)) / (1 - x)]

    sol = solve_ivp(rhs, (0.0, float(X.max())), [f10], t_eval=np.sort(np.unique(np.r_[0.0, X])),
                    rtol=1e-10, atol=1e-12)
    f1 = np.interp(X, sol.t, sol.y[0])
    F1 = instant_composition(f1, r1, r2)
    with np.errstate(invalid="ignore", divide="ignore"):
        Fbar = np.where(X > 0, (f10 - f1 * (1 - X)) / np.where(X > 0, X, 1), instant_composition(f10, r1, r2))
    return f1, F1, Fbar


def sequence_probabilities(f1, r1, r2):
    """Вероятности присоединения в концевой модели: p11 = r1 f1/(r1 f1 + f2),
    p22 = r2 f2/(r2 f2 + f1). Средние длины блоков 1/(1 − p11), 1/(1 − p22)."""
    f2 = 1 - f1
    return r1 * f1 / (r1 * f1 + f2), r2 * f2 / (r2 * f2 + f1)


def composition_drift_mass(w2_charge, r1, r2, mass_conversions, M1, M2, x_max=0.995):
    """Дрейф состава в массовых единицах, как его приводят справочники.

    w2_charge — массовая доля мономера 2 в загрузке; mass_conversions —
    массовые конверсии (доля превращённой массы мономеров); M1, M2 —
    молярные массы мономеров. Возвращает массовые доли звеньев 2 в
    мгновенно образующемся и в накопленном сополимере.
    Массовая конверсия X_m = X·M̄_нак/M̄_0, где X — мольная конверсия,
    M̄ — средняя молярная масса звена накопленного полимера и загрузки."""
    Xm_pts = np.asarray(mass_conversions, dtype=float)
    f10 = (1 - w2_charge) / M1 / ((1 - w2_charge) / M1 + w2_charge / M2)
    X = np.linspace(0.0, x_max, 2001)
    _, F1, Fbar = composition_drift(f10, r1, r2, X)

    def w2(F):                                  # мольная доля 1 → массовая доля 2
        return (1 - F) * M2 / ((1 - F) * M2 + F * M1)

    Xm = X * (Fbar * M1 + (1 - Fbar) * M2) / (f10 * M1 + (1 - f10) * M2)
    return np.interp(Xm_pts, Xm, w2(F1)), np.interp(Xm_pts, Xm, w2(Fbar))


# --- Ионная полимеризация --------------------------------------------------------
#
# «Живая» полимеризация: обрыва и передачи нет. Удобная переменная —
# u = k_p ∫[M]dt, среднее число звеньев, присоединённых цепью, которая
# начала расти в момент t = 0; ratio = k_i/k_p.

def living_averages(u, ratio=np.inf):
    """X_n, X_w и доля сработавшего инициатора для живых цепей.

    Цепь, начатая при u', к моменту u содержит 1 + Pois(u − u') звеньев, а
    инициатор расходуется как exp(−ratio·u). При ratio = ∞ все цепи
    начинаются сразу и X_w/X_n = 1 + u/(1 + u)² (распределение Пуассона)."""
    u = np.asarray(u, dtype=float)
    if np.isinf(ratio):
        s1, s2, used = u, u**2, np.ones_like(u)
    else:                                   # s = u − u', плотность ∝ exp(−r u') на (0, u)
        r = float(ratio)
        used = -np.expm1(-r * u)
        i1 = u - used / r                   # ∫ r e^{−r u'} (u − u') du'
        i2 = u**2 - 2 * i1 / r              # то же для (u − u')²
        s1, s2 = i1 / used, i2 / used
    return 1 + s1, (1 + 3 * s1 + s2) / (1 + s1), used


def living_progress(xn_target, ratio=np.inf):
    """Значение u, при котором на одну молекулу введённого инициатора
    израсходовано xn_target молекул мономера."""
    from scipy.optimize import brentq

    def excess(u):
        xn, _, used = living_averages(u, ratio)
        return float(xn * used) - xn_target

    hi = float(xn_target) + 1.0
    while excess(hi) < 0:
        hi *= 2
    return brentq(excess, 1e-9, hi)


def unimer(total, K, n):
    """Концентрация неассоциированных концов c при равновесии агрегатов из n
    концов: (RLi)_n ⇌ n RLi, K = cⁿ/[(RLi)_n]; баланс c + n cⁿ/K = total."""
    from scipy.optimize import brentq
    return brentq(lambda c: c + n * c**n / K - total, 0.0, total, xtol=1e-30, rtol=1e-12)


def ionic_xn(M, C_M, kt_over_kp=0.0):
    """Катионная полимеризация: 1/X_n = C_M + (k_t/k_p)/[M]."""
    return 1 / (C_M + kt_over_kp / np.asarray(M, dtype=float))
