import numpy as np
import pytest
from rti import compound_flow as cf


def test_apparent_index():
    g = 10.0
    num = np.log(cf.stress(g * 1.001, 6e4, 1e5, 0.2) / cf.stress(g, 6e4, 1e5, 0.2)) / np.log(1.001)
    assert cf.apparent_index(g, 6e4, 1e5, 0.2) == pytest.approx(num, rel=1e-3)
    assert cf.apparent_index(g, 0, 1e5, 0.2) == pytest.approx(0.2)


def test_defo_newtonian():
    # ньютоновская жидкость: F/A = 3η ε̇, A = A0 h0/h → F t = 3η A0 h0 (1/h1 − 1/h0)
    A0, h0, h1 = np.pi * 1e-4 / 4, 0.01, 0.004
    assert cf.defo_force(1e6, 1.0) == pytest.approx(3e6 * A0 * h0 * (1 / h1 - 1 / h0) / 30)


def test_defo_against_handbook():
    from rti.viscometry import consistency_from_mooney as k
    f = [cf.defo_force(k(m, 0.3), 0.3) / cf.G_ACC * 1e3 for m in (90, 120)]
    assert 1600 < f[0] < 1800 and 2150 < f[1] < 2350      # справочник, СКН: 1750–2150 гс


def test_squeeze_newtonian_stefan():
    assert cf.squeeze_force(1e5, 1.0, 0.02, 0.002, 1e-5) == pytest.approx(
        3 * np.pi * 1e5 * 0.02**4 * 1e-5 / (2 * 0.002**3))


def test_startup_steady():
    s = cf.startup(np.array([1e5]), 0.5, 6e4, 1e5, 0.2, 3e5, extra=0.5)[0]
    assert s == pytest.approx(cf.stress(0.5, 6e4, 1e5, 0.2))


def test_slope_against_power_law_spectrum():
    # G(t) = t^-a → G' ~ cos(πa/2), G'' ~ sin(πa/2)
    from scipy.special import gamma
    a = 0.3
    lam = np.logspace(-8, 8, 4001); H = lam**-a / gamma(a)
    d = np.log(lam[1] / lam[0])
    G1, G2 = np.sum(H * lam**2 / (1 + lam**2)) * d, np.sum(H * lam / (1 + lam**2)) * d
    assert G2 / G1 == pytest.approx(cf.loss_tangent_from_slope(a), rel=1e-2)
