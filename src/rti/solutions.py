"""Растворы полимеров: теория Флори–Хаггинса.

phi — объёмная доля полимера; r — отношение мольных объёмов полимера и
растворителя; chi — параметр взаимодействия. Энергия смешения — на моль
ячеек решётки (мольных объёмов растворителя), в единицах RT.
"""

import numpy as np
from scipy.optimize import brentq

R = 8.314462618


def mixing_energy(phi, chi, r, r1=1.0):
    """ΔG/RT = (1−φ)/r₁·ln(1−φ) + φ/r·ln φ + χφ(1−φ); r₁ > 1 — смесь полимеров."""
    phi = np.asarray(phi, dtype=float)
    return ((1 - phi) / r1 * np.log(1 - phi) + phi / r * np.log(phi)
            + chi * phi * (1 - phi))


def solvent_potential(phi, chi, r):
    """Δμ₁/RT растворителя: ln(1−φ) + (1 − 1/r)φ + χφ²."""
    phi = np.asarray(phi, dtype=float)
    return np.log1p(-phi) + (1 - 1 / r) * phi + chi * phi**2


def polymer_potential(phi, chi, r):
    """Δμ₂/RT полимера: ln φ − (r−1)(1−φ) + χr(1−φ)²."""
    phi = np.asarray(phi, dtype=float)
    return np.log(phi) - (r - 1) * (1 - phi) + chi * r * (1 - phi)**2


def critical_point(r, r1=1.0):
    """Критические доля полимера и χ (r₁ = 1 — раствор, r₁ > 1 — смесь)."""
    a, b = np.sqrt(r1), np.sqrt(r)
    return a / (a + b), 0.5 * (1 / a + 1 / b)**2


def spinodal_chi(phi, r, r1=1.0):
    """χ на спинодали: ∂²ΔG/∂φ² = 0."""
    phi = np.asarray(phi, dtype=float)
    return 0.5 * (1 / (r1 * (1 - phi)) + 1 / (r * phi))


def binodal(chi, r):
    """Составы сосуществующих фаз (φ′, φ″) раствора при χ > χ_кр."""
    phi_c, chi_c = critical_point(r)
    if chi <= chi_c:
        raise ValueError("χ не превышает критического: раствор однофазен")
    # спинодаль: 2χrφ² − (2χr + 1 − r)φ + 1 = 0; между корнями Δμ₁ растёт с φ
    b = 2 * chi * r + 1 - r
    disc = np.sqrt(b * b - 8 * chi * r)
    s1, s2 = (b - disc) / (4 * chi * r), (b + disc) / (4 * chi * r)
    mu1 = lambda phi: float(solvent_potential(phi, chi, r))

    def dense(lp):                          # φ″ с тем же Δμ₁, что у φ′ = exp(lp)
        target = mu1(np.exp(lp))
        return brentq(lambda p: mu1(p) - target, s2, 1 - 1e-15, xtol=1e-15)

    def gap(lp):                            # разность Δμ₂; ln φ′ берём без потерь
        phi1, phi2 = np.exp(lp), dense(lp)
        left = lp - (r - 1) * (1 - phi1) + chi * r * (1 - phi1)**2
        return left - float(polymer_potential(phi2, chi, r))

    low = -700.0
    if mu1(s2) < 0:                         # разбавленнее φ′ быть не может
        low = brentq(lambda lp: mu1(np.exp(lp)) - mu1(s2), -700.0, np.log(s1), xtol=1e-13)
        low += 1e-9 * abs(low)
    lp = brentq(gap, low, np.log(s1) - 1e-12, xtol=1e-12)
    return float(np.exp(lp)), dense(lp)


def chi_from_delta(d1, d2, V1, T=298.15, chi_s=0.0):
    """χ = χ_S + V₁(δ₁ − δ₂)²/RT; δ — МПа^½, V₁ — см³/моль."""
    return chi_s + V1 * (np.asarray(d1) - d2)**2 / (R * T)


def chi_from_a2(A2, V1, v2):
    """χ = ½ − A₂V₁/v₂²; A₂ — моль·см³/г², V₁ — см³/моль, v₂ — см³/г."""
    return 0.5 - A2 * V1 / v2**2
