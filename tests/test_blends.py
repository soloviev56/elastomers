import numpy as np
import pytest

from rti import blends as bl, solutions as sl


def test_gap_matches_critical_point():
    r = 2e5 / 0.93 / 100
    gap = bl.miscibility_gap(2e5, 2e5)
    assert sl.chi_from_delta(0, gap, 100.0) == pytest.approx(sl.critical_point(r, r)[1])
    assert bl.miscibility_gap(1e4, 1e4) > bl.miscibility_gap(1e4, 1e6) > gap


def test_inversion():
    assert bl.inversion_fraction(1, 1) == 0.5
    assert bl.inversion_fraction(1, 4) == pytest.approx(0.2)


def test_domain_diameter():
    assert bl.domain_diameter(np.pi) == pytest.approx(2)


def test_crosslink_split_against_kinetics():
    """Прямое интегрирование: агент всё время в равновесии между фазами."""
    phi, K, k1, k2 = 0.3, 2.0, 3.0, 1.0
    total, n1, n2, dt = 1.0, 0.0, 0.0, 1e-4
    for _ in range(100_000):
        c2 = total / (phi * K + 1 - phi)
        r1, r2 = k1 * K * c2, k2 * c2
        n1 += r1 * dt; n2 += r2 * dt
        total -= (phi * r1 + (1 - phi) * r2) * dt
    mean = phi * n1 + (1 - phi) * n2
    assert mean == pytest.approx(1, abs=1e-3)
    assert bl.crosslink_split(mean, phi, K, k1 / k2) == pytest.approx((n1, n2), rel=1e-6)


def test_permeability_limits():
    assert bl.permeability(1, 1, 0.4) == pytest.approx(1)
    assert bl.permeability(1, 0, 0.3) == pytest.approx(2 * 0.7 / 2.3)
    assert bl.permeability(2, 7, 0) == 2 and bl.permeability(2, 7, 1) == pytest.approx(7)


def test_bicontinuous_between_bounds():
    v = float(bl.bicontinuous((1.0, 100.0), (0.5, 0.5)))
    assert 1 / (0.5 + 0.5 / 100) < v < 50.5


def test_two_peaks_only_for_separate_phases():
    T = np.arange(-130, 21, 0.5)
    tan = lambda E: E.imag / E.real
    peaks = lambda y: int(np.sum((y[1:-1] > y[:-2]) & (y[1:-1] > y[2:]) & (y[1:-1] > 0.05)))
    two = bl.bicontinuous((bl.phase_modulus(T, -100), bl.phase_modulus(T, -60)), (0.5, 0.5))
    assert peaks(tan(two)) == 2
    assert peaks(tan(bl.phase_modulus(T, -80))) == 1
