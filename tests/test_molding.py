import math

import pytest

from rti import molding


def test_press_forces():
    # 32 МПа на плунжер 315 мм ≈ 2,5 МН
    F = molding.press_nominal_force(32e6, 0.315)
    assert F == pytest.approx(2.4937e6, rel=1e-3)
    assert molding.press_effective_force(F, 0.9) == pytest.approx(0.9 * F)
    with pytest.raises(ValueError):
        molding.press_effective_force(F, 1.2)


def test_area_and_compression_cavities():
    assert molding.max_projected_area(2.0e6, 8e6) == pytest.approx(0.25)
    # без отпрессовки: n = F/(p·S) ровно
    assert molding.cavities_compression(1.0e6, 5e6, 0.01) == 20
    # отпрессовка отнимает S_п/S_фп гнёзд
    assert molding.cavities_compression(1.0e6, 5e6, 0.01, 0.025) == 17
    assert molding.cavities_compression(1.0e3, 5e6, 0.01, 0.025) == 0


def test_injection_cavities():
    # 400 см³, гнездо 10 см³, литники 20 см³: 400/11,5 − 2 = 32,8
    assert molding.cavities_injection_volume(400e-6, 10e-6, 20e-6) == 32


def test_cavity_dimension():
    assert molding.cavity_dimension(98.0, 2.0) == pytest.approx(100.0)
    assert molding.cavity_dimension(50.0, 0.0) == 50.0
    with pytest.raises(ValueError):
        molding.cavity_dimension(50.0, 100.0)


def test_adiabatic_heating_and_productivity():
    assert molding.adiabatic_heating(100e6, 1000.0, 2000.0) == pytest.approx(50.0)
    assert molding.productivity(10, 6.0, 1.0) == pytest.approx(100.0)
    assert molding.productivity(10, 6.0, 0.9, presses=2) == pytest.approx(180.0)
    assert molding.injection_positions(6.0, 1.5) == 4
    assert molding.injection_positions(5.9, 1.5) == 3
    assert math.isclose(molding.injection_positions(1.0, 1.0), 1)
