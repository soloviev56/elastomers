import numpy as np
import pytest

from rti import dispersion as d


def test_doublet_and_rupture():
    assert d.doublet_force(1e5, 1e-6, 1e-6, "extension") == pytest.approx(2 * d.doublet_force(1e5, 1e-6, 1e-6))
    R = np.array([25, 50, 100.0])
    ref, X = d.fit_rupture(R, 90 * (R / 50) ** -0.8)
    assert (ref, X) == (pytest.approx(90), pytest.approx(0.8))
    assert d.surviving_radius(90 * 2**0.8, ref, X) == pytest.approx(25)


def test_erosion():
    assert d.eroded_volume(60, 1e4) == 0
    assert d.eroded_volume(117, 1e4) == pytest.approx(8280)      # опыт: около 8000–9500 мкм³
    assert d.eroded_by_energy(200, 100) == pytest.approx(d.eroded_volume(100, 2000))
    assert d.radius_after(10, 2000) == 0 and d.radius_after(10, 0) == pytest.approx(10)


def test_layers():
    assert d.layer_thinning(10) == pytest.approx(d.layer_thinning(10, 10))
    assert d.layer_thinning(100, 10) == pytest.approx(101**5)
    assert d.layer_thinning(5, 10) == pytest.approx(np.sqrt(26))


def test_passes():
    t = d.gap_turnover(0.1, 0.5, 0.7, 0.002, 30)
    assert d.gap_turnover(0.1, 0.5, 0.7, 0.002, 60) == pytest.approx(t / 2)
    assert d.passed_less(1, 2.0) == pytest.approx(np.exp(-2))
    assert d.passed_less(30, 2.0) == pytest.approx(1)


def test_random_cv_binomial():
    rng = np.random.default_rng(1)
    x = rng.binomial(1000, 0.1, 20000) / 1000
    assert x.std() / x.mean() == pytest.approx(d.random_cv(0.1, 1000), rel=0.03)
