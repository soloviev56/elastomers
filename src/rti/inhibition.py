"""Кинетика ингибированного окисления с вырожденным разветвлением.

Концентрации — ммоль на моль звеньев, время — с. Состояние: P — гидропероксиды,
c — ингибитор, Q — поглощённый кислород. Скорость продолжения цепи
X = k₂[RH][RO₂•] находится из стационарности радикалов:

    W = w0 + k_o·c + σ·k_d·P = X²/a² + f·X·c/A,

где A = k₂[RH]/k₃, a = k₂[RH]/√(2k_t), σ — радикалов на распад ROOH.
"""

from dataclasses import dataclass, replace

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import exp1


@dataclass(frozen=True)
class System:
    """Каучук с ингибитором; значения по умолчанию — полибутадиен, 100 °C."""
    A: float                     # k₂[RH]/k₃, ммоль/моль
    f: float = 2.0               # цепей на молекулу ингибитора
    w0: float = 1e-5             # собственное зарождение, ммоль/(моль·с)
    k_d: float = 4.1e-4          # распад ROOH на радикалы и продукты, с⁻¹
    sigma: float = 0.7           # радикалов на распад, 2δ
    P_inf: float = 14.5          # стационарная [ROOH] без ингибитора
    k_s: float = 0.0             # нерадикальное разрушение ROOH второй добавкой, с⁻¹
    k_o: float = 0.0             # прямое окисление ингибитора, с⁻¹
    k_v: float = 0.0             # потеря ингибитора без радикалов (испарение), с⁻¹

    @property
    def a2(self):
        """a² из стационара без ингибитора: P∞ = σa²/k_d."""
        return self.k_d * self.P_inf / self.sigma

    @property
    def s(self):
        """Радикалов на одну исчезнувшую молекулу ROOH с учётом разрушителя."""
        return self.sigma * self.k_d / (self.k_d + self.k_s)

    def rate(self, P, c):
        """Скорость продолжения цепи X (поглощение кислорода)."""
        W = self.w0 + self.k_o * c + self.sigma * self.k_d * P
        B = self.f * c / self.A
        return 2 * W / (B + np.sqrt(B**2 + 4 * W / self.a2))


def with_(system, **kw):
    """Та же система с изменёнными параметрами."""
    return replace(system, **kw)


def critical(system):
    """Критическая концентрация c_кр = A·s/(f − s); бесконечна при s ≥ f."""
    s, f = system.s, system.f
    return system.A * s / (f - s) if f > s else np.inf


def growth(system, c):
    """Показатель роста [ROOH] при концентрации c без квадратичного обрыва, с⁻¹."""
    s = system
    return s.sigma * s.k_d / s.f * (1 + s.A / np.asarray(c, float)) - (s.k_d + s.k_s)


def tau_linear(system, c0):
    """f·c0/w0 — индукционный период без разветвления."""
    return system.f * np.asarray(c0, float) / system.w0


def tau_branched(system, c0):
    """Квазистационарный индукционный период с разветвлением (k_o = k_v = 0)."""
    c0, k = np.asarray(c0, float), critical(system)
    u = np.maximum(c0, k)
    return (system.f - system.s) / system.w0 * (u - k - k * np.log(u / k))


def tau_loss(system, c0, k_loss):
    """Индукционный период без разветвления с потерей первого порядка."""
    return np.log1p(k_loss * tau_linear(system, c0)) / k_loss


def tau_autoinitiated(system, c0, P0):
    """Индукционный период при s = f и w0 = 0: c0/(k_d·A)·e^p·E₁(p), p = P0/A.

    Здесь P = P0 + A·ln(c0/c), порога нет.
    """
    p = np.asarray(P0, float) / system.A
    return np.asarray(c0, float) / (system.k_d * system.A) * np.exp(p) * exp1(p)


def oxygen_inhibited(A, t, tau):
    """Поглощённый кислород в индукционном периоде при постоянном зарождении."""
    return -A * np.log1p(-np.asarray(t, float) / tau)


def oxidize(system, c0, t_end, P0=0.0, level=None, Q_end=None, **kw):
    """Решение системы [P, c, Q](t).

    level — остановить, когда X = level·w∞ (w∞ = a²s, своя для системы);
    Q_end — остановить при поглощении Q_end.
    """
    s = system

    def rhs(t, y):
        P, c = max(y[0], 0.0), max(y[1], 0.0)
        X = s.rate(P, c)
        stop = X * c / s.A
        return [X + stop - (s.k_d + s.k_s) * P, -stop - (s.k_o + s.k_v) * c, X]

    def reached(t, y):
        if Q_end is not None:
            return y[2] - Q_end
        return s.rate(max(y[0], 0.0), max(y[1], 0.0)) / (level * s.a2 * s.s) - 1
    reached.terminal, reached.direction = True, 1
    return solve_ivp(rhs, (0, t_end), [P0, c0, 0.0], method="LSODA",
                     events=None if level is None and Q_end is None else reached,
                     rtol=1e-8, atol=1e-12, **kw)


def _time(system, c0, P0, **stop):
    end = 1e3 / system.k_d + 3 * tau_linear(system, c0)
    r = oxidize(system, c0, end, P0, **stop)
    return r.t_events[0][0] if len(r.t_events[0]) else np.inf


def delay(system, c0, P0=0.0, level=0.5):
    """Задержка окисления: сдвиг момента, когда X = level·w∞, с."""
    return _time(system, c0, P0, level=level) - _time(system, 0.0, P0, level=level)


def lifetime(system, c0, Q_end, P0=0.0):
    """Время до поглощения Q_end (ммоль/моль), с."""
    return _time(system, c0, P0, Q_end=Q_end)
