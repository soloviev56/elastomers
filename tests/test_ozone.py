import numpy as np
import pytest

from rti import ozone


def test_concentration():
    assert ozone.pphm_to_mg_m3(50) == pytest.approx(0.98, abs=0.01)
    # справочное правило: 1·10⁻⁶ % (масс.) = 0,6·10⁻⁶ % (об.)
    assert ozone.mass_percent_to_pphm(1e-6) == pytest.approx(0.6, abs=0.005)


def test_threshold():
    e, s = ozone.threshold(2e6, 40e-6)
    assert e == pytest.approx(0.02, abs=2e-4) and s == pytest.approx(2e6 * e)
    # энергия раздира краевого дефекта T = 2π·U·l при найденной деформации
    assert 2 * np.pi * (2e6 * e**2 / 2) * 40e-6 == pytest.approx(ozone.G_OZONE)


def test_rate_limits():
    # вдали от T_g скорость пропорциональна концентрации и не зависит от T
    a, b = ozone.crack_rate(1e-4, 90), ozone.crack_rate(2e-4, 90)
    assert b / a == pytest.approx(2, rel=1e-3)
    assert a == pytest.approx(1e-4 / 1.2e5, rel=1e-3)
    # у T_g — наоборот
    assert ozone.crack_rate(1e-4, 5) == pytest.approx(ozone.crack_rate(1e-2, 5), rel=1e-2)


def test_wax():
    s = ozone.wax_solubility(1.5, 3.0, 3.5)
    assert (3.0 - s) / (1.5 - s) == pytest.approx(3.5)
    assert s == pytest.approx(0.9)
