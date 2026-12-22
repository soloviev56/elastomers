import numpy as np
import pytest

from rti import solutions as s


def test_critical_point_is_on_spinodal():
    for r, r1 in ((100, 1), (1e4, 1), (500, 200)):
        phi, chi = s.critical_point(r, r1)
        assert s.spinodal_chi(phi, r, r1) == pytest.approx(chi)
        eps = 1e-4 * phi
        assert s.spinodal_chi(phi - eps, r, r1) > chi < s.spinodal_chi(phi + eps, r, r1)


@pytest.mark.parametrize("r,k", [(10, 1.05), (1000, 1.05), (1000, 1.3), (1e4, 1.02)])
def test_binodal_equal_potentials(r, k):
    chi = k * s.critical_point(r)[1]
    a, b = s.binodal(chi, r)
    assert a < s.critical_point(r)[0] < b
    assert s.solvent_potential(a, chi, r) == pytest.approx(s.solvent_potential(b, chi, r), abs=1e-10)
    assert s.polymer_potential(a, chi, r) == pytest.approx(s.polymer_potential(b, chi, r), abs=1e-8)


def test_binodal_requires_two_phases():
    with pytest.raises(ValueError):
        s.binodal(0.4, 1000)


def test_potentials_are_derivatives_of_mixing_energy():
    phi, chi, r, h = 0.3, 0.6, 50, 1e-5
    dg = (s.mixing_energy(phi + h, chi, r) - s.mixing_energy(phi - h, chi, r)) / (2 * h)
    assert s.mixing_energy(phi, chi, r) - phi * dg == pytest.approx(
        s.solvent_potential(phi, chi, r), abs=1e-8)


def test_chi_estimates():
    assert s.chi_from_a2(0.0, 100, 1.0) == 0.5
    assert s.chi_from_delta(17, 17, 100, chi_s=0.34) == pytest.approx(0.34)
    assert s.chi_from_delta(19, 17, 100) == pytest.approx(400 / (8.314 * 298.15), rel=1e-3)
