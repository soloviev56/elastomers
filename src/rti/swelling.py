"""Набухание сеток: уравнение Флори–Ренера и поправка на наполнитель.

v — объёмная доля каучука в набухшей сетке (без наполнителя);
V1 — мольный объём жидкости, см³/моль; nu — концентрация цепей, моль/м³.
"""

import numpy as np
from scipy.optimize import brentq

R = 8.314462618

# χ = a + b·v для пероксидных вулканизатов НК (Bristow, Watson, 1958)
CHI_NR = {"изооктан": (0.438, 0.250), "н-гептан": (0.460, 0.130),
          "бензол": (0.417, 0.104), "толуол": (0.378, 0.071)}
V1_LIQ = {"изооктан": 165.1, "н-гептан": 146.5, "бензол": 88.9, "толуол": 106.3}


def mixing_term(v, chi):
    """−[ln(1−v) + v + χv²] — «тяга» к набуханию, в единицах RT/V₁."""
    v = np.asarray(v, dtype=float)
    return -(np.log1p(-v) + v + chi * v**2)


def elastic_term(v, f=4, phantom=False):
    """Упругий множитель при νV₁: аффинный v^⅓ − 2v/f или фантомный (1−2/f)v^⅓."""
    v = np.asarray(v, dtype=float)
    return (1 - 2 / f) * np.cbrt(v) if phantom else np.cbrt(v) - 2 * v / f


def network_density(v, chi, V1, f=4, phantom=False):
    """Концентрация цепей по равновесному набуханию, моль/м³."""
    return mixing_term(v, chi) / (V1 * 1e-6 * elastic_term(v, f, phantom))


def equilibrium_fraction(nu, V1, a, b=0.0, f=4, phantom=False):
    """Равновесная доля каучука при χ = a + b·v."""
    def gap(v):
        return float(mixing_term(v, a + b * v) - nu * V1 * 1e-6 * elastic_term(v, f, phantom))
    return brentq(gap, 1e-6, 1 - 1e-12, xtol=1e-14)


def rubber_fraction(Q, rho1, rho2=0.92, w=1.0):
    """v по поглощению жидкости Q (г на г образца); w — массовая доля каучука."""
    vr = w / rho2
    return vr / (vr + np.asarray(Q, dtype=float) / rho1)


def kraus_m(v0, c):
    """Коэффициент m уравнения Крауса."""
    return 3 * c * (1 - np.cbrt(v0)) + v0 - 1


def kraus_ratio(phi, v0, c):
    """v₀/v_н = 1 − m·φ/(1−φ); φ — объёмная доля наполнителя."""
    return 1 - kraus_m(v0, c) * phi / (1 - phi)


def gum_fraction(vf, phi, c):
    """v₀ ненаполненной сетки по v_н наполненной резины."""
    return brentq(lambda v0: kraus_ratio(phi, v0, c) - v0 / vf, 1e-4, 1 - 1e-9)


def swelling_pressure(v, chi, V1, nu, T=298.15, f=4):
    """Давление набухания, Па: сколько нужно приложить, чтобы удержать долю v."""
    return R * T / (V1 * 1e-6) * (mixing_term(v, chi) - nu * V1 * 1e-6 * elastic_term(v, f))


def diffusion_uptake(fo, n=200):
    """Доля равновесного поглощения пластиной, открытой с двух сторон; fo = Dt/L²."""
    k = 2 * np.arange(n) + 1
    fo = np.asarray(fo, dtype=float)[..., None]
    return 1 - 8 / np.pi**2 * (np.exp(-k**2 * np.pi**2 * fo) / k**2).sum(axis=-1)


def water_by_salt(G, T, M=58.44, ions=2, rho=1.0e6):
    """Граммы воды на грамм соли, когда осмос капли уравновешен резиной.

    Предел раздувания полости в неогуковской среде 5G/2 = ions·c·R·T; G — Па.
    """
    c = 2.5 * G / (ions * R * T)              # моль/м³
    return rho / (c * M)
