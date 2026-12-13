import numpy as np
import pytest
from scipy.integrate import quad

from rti import mwd


def test_tager_example():
    # Тагер (2007, гл. 14): 100 молекул M = 1e3, 200 — 1e4, 200 — 1e5
    Mn, Mw, _ = mwd.averages([100, 200, 200], [1e3, 1e4, 1e5])
    assert Mn == pytest.approx(44200)
    assert Mw == pytest.approx(2.0201e12 / 2.21e7)


def test_monodisperse():
    assert mwd.averages([5], [1e5]) == pytest.approx((1e5, 1e5, 1e5))


def test_mass_and_number_consistent():
    N, M = np.array([3.0, 1.0, 2.0]), np.array([1e4, 5e4, 2e5])
    w = N * M / (N * M).sum()
    assert mwd.averages_from_mass(w, M) == pytest.approx(mwd.averages(N, M))


@pytest.mark.parametrize("k", [0.5, 1.0, 3.0])
def test_schulz_zimm_moments(k):
    Mn = 1e5
    w = lambda M: mwd.schulz_zimm_w(M, Mn, k)
    up = 60 * Mn
    norm = quad(w, 0, up, limit=400)[0]
    inv = quad(lambda M: w(M) / M, 0, up, limit=400)[0]
    m1 = quad(lambda M: w(M) * M, 0, up, limit=400)[0]
    m2 = quad(lambda M: w(M) * M**2, 0, up, limit=400)[0]
    assert norm == pytest.approx(1, rel=1e-6)
    n, ww, z = mwd.schulz_zimm_averages(Mn, k)
    assert 1 / inv == pytest.approx(n, rel=1e-5)
    assert m1 == pytest.approx(ww, rel=1e-6)
    assert m2 / m1 == pytest.approx(z, rel=1e-6)
    assert z + n == pytest.approx(2 * ww)


def test_mv_between_mn_and_mw_and_limits():
    Mn, k = 1e5, 1.0
    _, Mw, _ = mwd.schulz_zimm_averages(Mn, k)
    mv = mwd.schulz_zimm_mv(Mn, k, 0.7)
    assert Mn < mv < Mw
    assert mwd.schulz_zimm_mv(Mn, k, 1.0) == pytest.approx(Mw)
    # дискретная проверка
    M = np.linspace(1, 4e6, 400001)
    w = mwd.schulz_zimm_w(M, Mn, k)
    assert mwd.viscosity_average(w, M, 0.7) == pytest.approx(mv, rel=1e-4)


def test_universal_calibration_roundtrip():
    Mu = mwd.universal_calibration(2e5, 1.56e-4, 0.80, 0.601e-4, 0.85)
    assert 0.601e-4 * Mu**1.85 == pytest.approx(1.56e-4 * 2e5**1.8)
    assert mwd.universal_calibration(1e5, 1e-4, 0.7, 1e-4, 0.7) == pytest.approx(1e5)


def test_power_fit():
    x = np.array([1.0, 2.0, 4.0, 8.0])
    b, C = mwd.power_fit(x, 3 * x**3.4)
    assert b == pytest.approx(3.4) and C == pytest.approx(3)
