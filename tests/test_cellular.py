import numpy as np
import pytest
from rti import cellular as ce


def test_foam_limits():
    assert ce.open_modulus(1, 2e6) == 2e6
    assert ce.gas_stress(0.5, 0.0, 1.0) == pytest.approx(1.0)        # закон Бойля: объём вдвое меньше
    e = 1e-6
    assert ce.gas_stress(e, 0.2, 1.0) / e == pytest.approx(1 / 0.8, rel=1e-4)
    assert ce.closed_modulus(0.2, 2e6) > ce.open_modulus(0.2, 2e6)


def test_conductivity_limits():
    assert ce.foam_conductivity(1) == pytest.approx(0.16)
    assert ce.foam_conductivity(0) == pytest.approx(0.026)


def test_films():
    assert ce.knife_film(2e-4) == 1e-4
    y = np.linspace(0, 1, 1001)                                       # расход сдвигового течения = U·h
    assert np.trapezoid(y, y) == pytest.approx(ce.knife_film(1.0))
    assert ce.dip_film(8.0, 1e-3, 780) / ce.dip_film(1.0, 1e-3, 780) == pytest.approx(4)
    assert ce.dry_thickness(1e-3, 0.1, 800, 1000) == pytest.approx(8e-5)


def test_dilution():
    """1 моль/с паров при нижнем пределе 1 % и доле 25 %: 400 молей воздуха в секунду."""
    assert ce.dilution_air(0.1, 100, 0.01) == pytest.approx(400 * 8.314462 * 298.15 / 101325)


def test_balloon():
    assert ce.balloon_radius_ratio(8) == pytest.approx(2)
    assert ce.spark_energy(2e-12, 1e4) == pytest.approx(1e-4)
