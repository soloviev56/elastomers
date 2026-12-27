"""Функциональные группы каучуков: сколько их, как они распределены и сколько нужно реагента.

Массовые доли — от 0 до 1, молярные массы — г/моль, концентрация групп — моль на кг каучука.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import N_A, R

CL, S, CH2 = 35.45, 32.06, 14.027


def density(w, M):
    """Групп на кг каучука, моль/кг, по массовой доле характерного элемента (или мономера) w."""
    return 1e3 * np.asarray(w, float) / M


def spacing(w, M):
    """Масса каучука на одну группу, г/моль."""
    return M / np.asarray(w, float)


def chlorinated_fraction(w):
    """Доля атомов углерода полиэтилена, несущих хлор, по массовой доле хлора w."""
    w = np.asarray(w, float)
    return w * CH2 / (CL - w * (CL - 1.008))


def long_runs(x, L):
    """Доля незамещённых CH₂ в отрезках не короче L, если замещение случайно (вероятность x)."""
    q = 1 - np.asarray(x, float)
    return q ** (L - 1) * (L * (1 - q) + q)


def monomer_shares(w, M):
    """Мольные доли звеньев по массовым."""
    n = np.asarray(w, float) / np.asarray(M, float)
    return n / n.sum()


def oxidant_dose(M_n, M_ox, groups=2.0, per_group=0.5):
    """Стехиометрическая доза реагента, масс. ч. на 100 масс. ч. олигомера с groups концевых групп."""
    return 100 * groups * per_group * M_ox / M_n


def mc_from_branches(M_unit, x3):
    """Масса цепи между узлами, г/моль, если цепь длинна, а долю x3 звеньев составляет
    трёхфункциональный мономер: на узел приходится 3/2 цепи."""
    return M_unit / x3 / 1.5


def modulus(rho, Mc, T=298.15):
    """Модуль сдвига аффинной сетки, Па (rho — кг/м³, Mc — г/моль)."""
    return rho * R * T / (Mc * 1e-3)


def neutral_dose(w_acid, M_acid, M_ox, per_group=0.5):
    """Доза оксида металла, масс. ч., на все кислотные группы каучука. per_group = 0,5 —
    средняя соль (один двухвалентный ион на две группы), 1 — основная."""
    return 100 * w_acid / M_acid * per_group * M_ox


def cluster_spacing(c, pairs, rho):
    """Среднее расстояние между центрами ионных кластеров, м: c — ионных групп, моль/кг,
    pairs — групп в кластере, rho — плотность, кг/м³ (кубическая укладка)."""
    return (np.asarray(pairs, float) / (c * rho * N_A)) ** (1 / 3)


def agent_crosslinks(groups, agent):
    """Сшивок, моль/кг, от двухконцевого агента: groups — групп каучука, agent — молекул агента, моль/кг.

    Реакция идёт до конца, оба конца агента одинаковы и независимы. При недостатке агента
    сшивает каждая молекула; при избытке групп не хватает, и часть молекул висит на одном конце.
    """
    B = np.asarray(agent, float)
    p = np.minimum(1.0, groups / (2 * np.where(B > 0, B, 1.0)))
    return B * p**2


def dangling(groups, agent):
    """Молекул агента, привитых одним концом, моль/кг (те же допущения)."""
    B = np.asarray(agent, float)
    p = np.minimum(1.0, groups / (2 * np.where(B > 0, B, 1.0)))
    return 2 * B * p * (1 - p)
