"""Радиационная химия каучуков: выходы, гелеобразование, режим облучения.

G — радиационно-химический выход, число актов на 100 эВ поглощённой энергии;
D — поглощённая доза, Гр (Дж/кг); M — г/моль; концентрации — моль/кг.
Один акт сшивания соединяет два звена (два сшитых звена на связь).
"""

import numpy as np
from scipy.constants import N_A, e
from scipy.integrate import solve_bvp

from rti.structure import crosslink_chains

MOL_PER_J = 1.0 / (100.0 * e * N_A)      # моль актов на джоуль при G = 1


def events_per_kg(G, D):
    """Число актов на 1 кг полимера, моль/кг: G·D/(100 эВ·N_A)."""
    return np.asarray(G, dtype=float) * MOL_PER_J * np.asarray(D, dtype=float)


def charlesby_pinner_rhs(D, Gx, Gs, Mn):
    """Правая часть s + √s = G_s/(2G_x) + 1/(2·c·G_x·M_n·D) (M_w = 2M_n)."""
    Mn_kg = Mn * 1e-3
    return Gs / (2 * Gx) + 1.0 / (2 * events_per_kg(Gx, D) * Mn_kg)


def sol_fraction(D, Gx, Gs, Mn):
    """Доля золя по Чарлзби–Пиннеру; до гель-дозы равна 1."""
    y = np.asarray(charlesby_pinner_rhs(D, Gx, Gs, Mn), dtype=float)
    root = 0.5 * (np.sqrt(1 + 4 * y) - 1)
    return np.minimum(root**2, 1.0)


def gel_dose(Gx, Gs, Mn):
    """Гель-доза, Гр: s = 1. При G_s ≥ 4G_x гель не образуется (inf)."""
    if Gs >= 4 * Gx:
        return np.inf
    return 1.0 / (2 * MOL_PER_J * Gx * Mn * 1e-3 * (2 - Gs / (2 * Gx)))


def fit_charlesby_pinner(D, s):
    """Прямая s + √s = b + a/D. Возвращает G_s/G_x = 2b, G_x·M_n (г/моль)
    и гель-дозу a/(2 − b), Гр."""
    D, s = np.asarray(D, dtype=float), np.asarray(s, dtype=float)
    a, b = np.polyfit(1 / D, s + np.sqrt(s), 1)
    return 2 * b, 1e3 / (2 * MOL_PER_J * a), a / (2 - b)


def network_chains(Gx, D, rho):
    """Концентрация цепей сетки без поправок на концы и разрывы, моль/м³:
    два отрезка цепи на каждую четырёхфункциональную связь; rho — кг/м³."""
    return 2 * events_per_kg(Gx, D) * rho


def simulate_sol(lengths, crosslinks_per_unit, scissions_per_unit, rng):
    """Доля золя после случайных разрывов и сшиваний цепей (моделирование).

    lengths — числа звеньев исходных цепей. Сначала разрезает цепи в
    случайных местах, затем соединяет случайные пары звеньев."""
    lengths = np.asarray(lengths, dtype=int)
    ends = np.cumsum(lengths)
    total = int(ends[-1])
    cuts = rng.integers(1, total, size=rng.poisson(scissions_per_unit * total))
    borders = np.unique(np.concatenate(([0], ends, cuts)))
    pieces = np.diff(borders)
    return 1.0 - crosslink_chains(pieces, rng.poisson(crosslinks_per_unit * total), rng)


def adiabatic_rise(D, cp):
    """Нагрев при дозе D без теплоотвода, K; cp — Дж/(кг·К)."""
    return np.asarray(D, dtype=float) / cp


def throughput(power, efficiency, D):
    """Производительность облучения, кг/с: доля efficiency мощности (Вт)
    пучка поглощается изделием в дозе D."""
    return efficiency * power / np.asarray(D, dtype=float)


def oxidized_depth(permeability, pressure, rate):
    """Глубина окисления с одной поверхности, м: √(2·P·p/r).

    permeability — моль/(м·с·Па), pressure — давление O₂, Па,
    rate — скорость поглощения O₂ (нулевой порядок), моль/(м³·с)."""
    return np.sqrt(2 * permeability * pressure / np.asarray(rate, dtype=float))


def oxidation_profile(phi, beta, n=201):
    """Стационарный профиль окисления пластины толщиной L, обдуваемой с двух
    сторон (кинетика r = r₀(1 + β)u/(1 + βu), u — доля поверхностной
    концентрации O₂; Канлифф и Дэвис, Гиллен и Клаф).

    phi = r₀L²/(P·p). Возвращает x/L (0…½), u и r/r₀."""
    a = phi * (1 + beta)
    x = np.linspace(0.0, 0.5, n)

    def rhs(_, y):
        u = np.clip(y[0], 0.0, None)
        return np.vstack((y[1], a * u / (1 + beta * u)))

    k = np.sqrt(phi)
    guess = np.vstack((np.exp(-k * x), -k * np.exp(-k * x)))
    sol = solve_bvp(rhs, lambda l, r: np.array([l[0] - 1, r[1]]), x, guess,
                    tol=1e-6, max_nodes=20000)
    if not sol.success:
        raise RuntimeError(sol.message)
    u = sol.sol(x)[0]
    return x, u, (1 + beta) * u / (1 + beta * u)


def two_networks(D, nu0, Gx, Gs, rho):
    """Облучение деформированной резины: уцелевшие цепи исходной сетки и
    цепи, сшитые в деформированном состоянии, моль/м³. Разрывы новых цепей
    не учтены."""
    D = np.asarray(D, dtype=float)
    return nu0 * np.exp(-events_per_kg(Gs, D) * rho / nu0), network_chains(Gx, D, rho)
