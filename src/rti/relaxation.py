"""Температурно-временная эквивалентность: уравнение Вильямса–Лэндела–Ферри
(ВЛФ) и связанные оценки.

    lg a_T = −C1 (T − T_ref) / (C2 + T − T_ref),

«универсальные» константы при T_ref = T_g: C1 = 17,44, C2 = 51,6 K
(Тагер, 2007, ур. 5.54; Тугов и Кострыкина, 1989, ур. 4.51). Формула
применима примерно в интервале T_g < T < T_g + 100 K.
"""

import numpy as np

C1_UNIVERSAL = 17.44
C2_UNIVERSAL = 51.6


def wlf_log_aT(dT, C1=C1_UNIVERSAL, C2=C2_UNIVERSAL):
    """lg a_T при T − T_ref = dT (K); dT > −C2."""
    dT = np.asarray(dT, dtype=float)
    if np.any(dT <= -C2):
        raise ValueError("ВЛФ определено только при T − T_ref > −C2")
    return -C1 * dT / (C2 + dT)


def wlf_dT_for_decades(n, C1=C1_UNIVERSAL, C2=C2_UNIVERSAL):
    """На сколько кельвинов выше T_ref времена релаксации меньше в 10^n раз:
    решение C1 x/(C2 + x) = n, x = n C2/(C1 − n) (n < C1)."""
    n = np.asarray(n, dtype=float)
    if np.any(n >= C1):
        raise ValueError("n должно быть меньше C1")
    return n * C2 / (C1 - n)


def kargin_slonimsky_dT(lg_M_ratio, B, C):
    """Интервал высокоэластичности T_т − T_с по уравнению Каргина–Слонимского
    lg M = lg M_s + B x/(C + x): x = C y/(B − y), y = lg(M/M_s) < B."""
    y = np.asarray(lg_M_ratio, dtype=float)
    if np.any(y >= B):
        raise ValueError("lg(M/M_s) должно быть меньше B")
    return C * y / (B - y)
