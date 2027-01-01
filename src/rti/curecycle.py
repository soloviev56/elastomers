"""Оптимизация режима вулканизации пластины: прогрев + кинетика с реверсией.

Кинетика: индукционный период → предшественник A → лабильная сшивка P
(константа k) → устойчивая S (доля s) или распад (k_r). Температуры — °C,
время — с, энергии активации — Дж/моль.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from rti import cureheat, reversion


@dataclass(frozen=True)
class Mix:
    """Смесь: константы при T_ref, с⁻¹; t_ind — индукционный период при T_ref."""
    k: float
    k_r: float
    t_ind: float
    s: float
    E: float
    E_r: float
    T_ref: float = 160.0
    a: float = 1.7e-7            # температуропроводность, м²/с
    lam: float = 0.285           # теплопроводность, Вт/(м·К)

    def rates(self, T):
        f = cureheat.shift(T, self.T_ref, self.E)
        return self.k * f, self.k_r * cureheat.shift(T, self.T_ref, self.E_r), f / self.t_ind

    def best(self, T):
        """Наибольшая густота при постоянной температуре T."""
        k, kr, _ = self.rates(T)
        return reversion.density_max(float(kr / k), self.s)


def cure_history(t, T, mix):
    """Густота сетки в точках с температурой T[время, точка]; шаг — точно при средней T."""
    T = np.asarray(T, float)
    T = T[:, None] if T.ndim == 1 else T
    A, P, S, ind = np.ones(T.shape[1]), np.zeros(T.shape[1]), np.zeros(T.shape[1]), np.zeros(T.shape[1])
    out = np.zeros_like(T)
    for i in range(1, len(t)):
        h = t[i] - t[i - 1]
        k, kr, f = mix.rates((T[i] + T[i - 1]) / 2)
        part = np.clip((ind + h * f - 1) / (h * f), 0, 1)        # часть шага после индукции
        ind = ind + h * f
        x, y = k * h * part, kr * h * part
        d = np.where(np.abs(kr - k) < 1e-12, 1e-12, kr - k)
        P_new = P * np.exp(-y) + A * k / d * (np.exp(-x) - np.exp(-y))
        A_new = A * np.exp(-x)
        S = S + mix.s * (A - A_new + P - P_new)
        A, P = A_new, P_new
        out[i] = P + S
    return out


def plate(size, program, mix, T0=20.0, cool=3600.0, T_air=25.0, h_air=11.4, cells=20, dt=10.0):
    """Симметричный прогрев пластины толщиной size (м) и остывание на воздухе.

    program — [(T, длительность), ...]: температура поверхности по ступеням.
    Возвращает dict: t, r, T, x (последний столбец — поверхность), t_mold.
    """
    dr = size / 2 / cells
    a, k = mix.a, mix.lam
    ends = np.cumsum([d for _, d in program])
    t_mold = float(ends[-1])
    g = a / dr**2
    base = np.diag(np.r_[np.full(cells - 1, g), 0.0] + np.r_[0.0, np.full(cells - 1, g)])
    base -= np.diag(np.full(cells - 1, g), 1) + np.diag(np.full(cells - 1, g), -1)
    u = h_air * dr / (2 * k)
    side = {True: 2 * g, False: 2 * g * u / (1 + u)}             # обмен крайней ячейки со средой

    def factor(mold, h):
        M = np.eye(cells) + h * base
        M[-1, -1] += h * side[mold]
        return lu_factor(M)

    times, field = [0.0], [np.full(cells + 1, float(T0))]
    T = np.full(cells, float(T0))
    stages = [(temp, d, True) for temp, d in program if d > 0] + ([(T_air, cool, False)] if cool else [])
    for env, span, mold in stages:
        n = max(1, int(np.ceil(span / dt - 1e-9)))
        h = span / n
        lu = factor(mold, h)
        for _ in range(n):
            b = T.copy()
            b[-1] += h * side[mold] * env
            T = lu_solve(lu, b, check_finite=False)
            surf = env if mold else (T[-1] + u * env) / (1 + u)
            times.append(times[-1] + h)
            field.append(np.r_[T, surf])
    times, field = np.array(times), np.array(field)
    return {"t": times, "r": np.r_[(np.arange(cells) + 0.5) * dr, size / 2], "T": field,
            "x": cure_history(times, field, mix), "t_mold": t_mold}


def quality(result, x_ref):
    """Наименьшая по сечению конечная густота сетки, в долях x_ref."""
    return float(result["x"][-1].min() / x_ref)


def best_constant(size, t_mold, mix, x_ref, temps, **kw):
    """Лучшая постоянная температура формы при заданном времени: (Q, T)."""
    return max((quality(plate(size, [(T, t_mold)], mix, **kw), x_ref), T) for T in temps)


def with_(mix, **changes):
    """Та же смесь с изменёнными параметрами."""
    return replace(mix, **changes)
