"""Химическое строение цепей: молярные массы звеньев, состав сополимеров,
статистика последовательностей и тактичности, гелеобразование при
статистическом сшивании.

Молярные массы — г/моль; доли — безразмерные (0…1).
"""
from __future__ import annotations

import re

import numpy as np
from scipy import optimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Стандартные атомные массы ИЮПАК (сокращённые значения), г/моль
ATOMIC_MASS = {
    "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998, "Si": 28.085, "S": 32.06, "Cl": 35.45,
    "Br": 79.904, "I": 126.90,
    "K": 39.098, "Mg": 24.305, "Ca": 40.078, "Zn": 65.38,
    "B": 10.81, "Al": 26.982, "Sb": 121.76,
}


def formula_mass(formula: str) -> float:
    """Молярная масса по брутто-формуле вида 'C5H8', 'C2H6OSi', г/моль."""
    total = 0.0
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if el not in ATOMIC_MASS:
            raise ValueError(f"нет атомной массы для {el}")
        total += ATOMIC_MASS[el] * (int(n) if n else 1)
    return total


def element_mass_fraction(units, element: str) -> float:
    """Массовая доля элемента в сополимере. `units` — словарь
    {брутто-формула звена: мольная доля}, например
    {"C2H2F2": 0.78, "C3F6": 0.22}; доли нормируются."""
    num = den = 0.0
    for formula, x in units.items():
        count = sum(int(n) if n else 1
                    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula) if el == element)
        num += x * count * ATOMIC_MASS[element]
        den += x * formula_mass(formula)
    return num / den


def mole_fractions(mass_fractions, molar_masses):
    """Мольные доли звеньев по массовым долям: x_i = (w_i/M_i) / Σ(w_j/M_j)."""
    w = np.asarray(mass_fractions, dtype=float)
    m = np.asarray(molar_masses, dtype=float)
    n = w / m
    return n / n.sum()


def mass_fractions(mole_fractions_, molar_masses):
    """Массовые доли звеньев по мольным: w_i = x_i M_i / Σ(x_j M_j)."""
    x = np.asarray(mole_fractions_, dtype=float)
    m = np.asarray(molar_masses, dtype=float)
    g = x * m
    return g / g.sum()


def iodine_value(mass_per_double_bond):
    """Теоретическое йодное число: г I₂ на 100 г вещества, если на каждые
    `mass_per_double_bond` грамм приходится одна двойная связь C=C."""
    return 100.0 * formula_mass("I2") / np.asarray(mass_per_double_bond, dtype=float)


def acid_number(molar_mass, n_acid_groups: int = 1):
    """Теоретическое кислотное число: мг KOH на 1 г кислоты с молярной
    массой `molar_mass` (г/моль) и `n_acid_groups` группами COOH."""
    return 1000.0 * n_acid_groups * formula_mass("KOH") / np.asarray(molar_mass, dtype=float)


# --- Последовательности звеньев (бернуллиевская статистика) -----------------

def bernoulli_run_number_fraction(n, p):
    """Доля последовательностей (блоков) звеньев A длиной n среди всех блоков A
    в бернуллиевской цепи, где каждое звено — A с вероятностью p:
    P(n) = p^(n−1)(1 − p)."""
    n = np.asarray(n, dtype=float)
    return p ** (n - 1) * (1 - p)


def bernoulli_mean_run(p):
    """Среднечисловая длина блока A: 1/(1 − p)."""
    return 1.0 / (1.0 - p)


def bernoulli_unit_fraction_in_runs(n, p):
    """Доля звеньев A, находящихся в блоках длиной ровно n: n p^(n−1)(1 − p)²."""
    n = np.asarray(n, dtype=float)
    return n * p ** (n - 1) * (1 - p) ** 2


def unit_fraction_in_runs_at_least(L, p):
    """Доля звеньев A в блоках длиной не меньше L: p^(L−1)·[L(1 − p) + p].

    Верна для любой последовательности с геометрическим распределением длин
    блоков A: для бернуллиевской p — доля звеньев A, для марковской
    (концевая модель сополимеризации) p — вероятность p_AA того, что за
    звеном A следует A."""
    L = np.asarray(L, dtype=float)
    return p ** (L - 1) * (L * (1 - p) + p)


def random_sequence(n_units, p, rng):
    """Бернуллиевская последовательность: массив bool (True — звено A)."""
    return rng.random(n_units) < p


def markov_sequence(n_units, p_aa, p_bb, rng):
    """Марковская последовательность первого порядка (концевая модель):
    за A следует A с вероятностью p_aa, за B следует B с вероятностью p_bb.
    Массив bool (True — звено A); первое звено — из стационарного состава."""
    u = rng.random(n_units)
    seq = np.empty(n_units, dtype=bool)
    seq[0] = u[0] < (1 - p_bb) / ((1 - p_aa) + (1 - p_bb))
    for i in range(1, n_units):
        seq[i] = u[i] < (p_aa if seq[i - 1] else 1 - p_bb)
    return seq


def markov_composition(p_aa, p_bb):
    """Доля звеньев A в марковской цепи: (1 − p_bb)/[(1 − p_aa) + (1 − p_bb)]."""
    return (1 - p_bb) / ((1 - p_aa) + (1 - p_bb))


def run_lengths(seq):
    """Длины всех блоков True в булевой последовательности."""
    s = np.concatenate(([False], np.asarray(seq, dtype=bool), [False]))
    d = np.diff(s.astype(int))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return ends - starts


def bernoulli_triads(pm):
    """Доли триад (mm, mr, rr) при бернуллиевском присоединении с вероятностью
    мезо-диады pm."""
    return pm ** 2, 2 * pm * (1 - pm), (1 - pm) ** 2


# --- Гелеобразование при статистическом сшивании ----------------------------

def sol_fraction_monodisperse(gamma):
    """Доля золя s при статистическом сшивании одинаковых первичных цепей;
    gamma — число сшитых звеньев на цепь. Решение s = exp[−γ(1 − s)]
    (наименьший корень; при γ ≤ 1 s = 1)."""
    gamma = float(gamma)
    if gamma <= 1.0:
        return 1.0
    f = lambda s: s - np.exp(-gamma * (1 - s))
    return optimize.brentq(f, 0.0, 1.0 - 1e-12)


def sol_fraction_most_probable(gamma_w):
    """Доля золя при наиболее вероятном ММР первичных цепей (M_w = 2M_n);
    gamma_w — число сшитых звеньев на среднемассовую цепь.
    Решение s + √s = 2/γ_w (при γ_w ≤ 1 s = 1)."""
    gamma_w = float(gamma_w)
    if gamma_w <= 1.0:
        return 1.0
    # t = √s — положительный корень t² + t − 2/γ_w = 0
    t = (-1 + np.sqrt(1 + 8 / gamma_w)) / 2
    return t * t


def crosslink_chains(lengths, n_crosslinks, rng):
    """Статистическое сшивание: соединяет n_crosslinks пар случайно выбранных
    звеньев (выбор звена равновероятен) и возвращает массовую долю
    наибольшего кластера. lengths — числа звеньев первичных цепей."""
    lengths = np.asarray(lengths, dtype=int)
    owner = np.repeat(np.arange(lengths.size), lengths)      # звено → цепь
    a = owner[rng.integers(0, owner.size, n_crosslinks)]
    b = owner[rng.integers(0, owner.size, n_crosslinks)]
    graph = coo_matrix((np.ones(n_crosslinks), (a, b)), shape=(lengths.size,) * 2)
    _, labels = connected_components(graph, directed=False)
    mass = np.bincount(labels, weights=lengths)
    return mass.max() / lengths.sum()
