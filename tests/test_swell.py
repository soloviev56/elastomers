import numpy as np
import sympy as sp
from scipy.integrate import quad

from rti import swell as sw


def test_tanner_from_free_recovery():
    """Лодж: B_zz = 1 + 2S², сброс сдвига даёт 1 + S²; равновесие осевой силы по сечению."""
    S, x = sp.symbols("S x", positive=True)
    B = sp.Matrix([[1 + 2 * S**2, S], [S, 1]])
    F = sp.Matrix([[1, -S], [0, 1]])
    rec = sp.simplify(F * B * F.T)
    assert rec == sp.Matrix([[1 + S**2, 0], [0, 1]])
    b6 = sp.integrate((1 + (S * x) ** 2) * 2 * x, (x, 0, 1))
    b4 = sp.integrate(1 + (S * x) ** 2, (x, 0, 1))
    assert sp.simplify(b6 - (1 + S**2 / 2)) == 0 and sp.simplify(b4 - (1 + S**2 / 3)) == 0
    assert np.isclose(sw.swell_ratio(3, offset=0), 5.5 ** (1 / 6))
    assert np.isclose(sw.swell_ratio(3, "slit", offset=0), 4 ** 0.25)


def test_inverse_and_han_table():
    for die in ("round", "slit"):
        assert np.isclose(sw.recoverable_shear(sw.swell_ratio(4.2, die), die), 4.2)
    # Хан, табл. V.1: B = 1,925, τ = 0,1039 МПа → N₁ = 2,076 МПа (без слагаемого 0,1)
    assert np.isclose(2 * 0.1039 * sw.recoverable_shear(1.925, offset=0), 2.076, rtol=3e-3)


def test_wagner_integrals():
    G, lam, g, k = 2.0, 3.0, 0.7, 0.18
    m = lambda s: G / lam * np.exp(-s / lam - k * g * s)
    t, n1 = sw.wagner(g, [G], [lam], k)
    assert np.isclose(t, quad(lambda s: m(s) * g * s, 0, np.inf)[0])
    assert np.isclose(n1, quad(lambda s: m(s) * (g * s) ** 2, 0, np.inf)[0])
    t0, n0 = sw.wagner(g, [G], [lam], 0)
    assert np.isclose(n0 / (2 * t0), lam * g)


def test_spacing_and_residence():
    assert np.isclose(sw.residence_time(20, 100), 1.6)
    assert np.isclose(sw.ridge_spacing(10, 2e-3, 5) / sw.ridge_spacing(10, 0.5e-3, 5, die="slit"), 3)


def test_stick_slip_period():
    """При постоянных расходах ветвей период считается точно."""
    V, b, Q = 1e-5, 5e-10, 2e-8
    t, p, q = sw.stick_slip(Q, V, b, 25e6, 20e6, lambda p: 0.5 * Q, lambda p: 2 * Q, periods=3)
    dt = b * V * 5e6 / Q
    assert np.isclose(t[-1] / 3, dt / 0.5 + dt / 1.0, rtol=5e-3)
    assert np.isclose(q[:-1].mean(), Q, rtol=5e-3) and p.max() < 25.1e6
