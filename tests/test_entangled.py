import numpy as np
import pytest

from rti import entangled as en
from rti import hyperelastic as he

L = np.linspace(1.2, 3.0, 25)


def test_phantom_is_neo_hookean():
    for mode in he.MODES:
        assert en.nominal_stress(en.phantom(0.4), L, mode) == pytest.approx(he.neo_hooke(L, mode, 0.2), rel=1e-6)


def test_constrained_junction_limits_and_modulus():
    assert en.constrained_modulus(1.0, 0.0) == 1.0
    assert en.constrained_modulus(1.0, 1e7) == pytest.approx(2.0, rel=1e-5)
    assert en.constrained_modulus(1.0, 1e7, f=3) == pytest.approx(3.0, rel=1e-5)
    for kappa in (1.0, 5.0, 20.0):
        small = en.reduced(en.constrained_junctions(1.0, kappa), np.array([0.999, 1.001])).mean()
        assert small == pytest.approx(en.constrained_modulus(1.0, kappa), rel=1e-3)
    # большое растяжение освобождает узлы
    assert en.reduced(en.constrained_junctions(1.0, 5.0), 30.0) == pytest.approx(1.0, abs=0.01)


def test_nonaffine_tube_closed_form():
    assert en.reduced(en.nonaffine_tube(1.0), L) == pytest.approx(1 / (L - L**0.5 + 1), rel=1e-6)


def test_tubes_are_normalised_to_modulus():
    for e in (en.nonaffine_tube(0.3), en.extended_tube(0.3, 0.2), en.extended_tube(0.3, 1.0), en.slip_links(0.3)):
        for mode in he.MODES:
            assert np.mean(en.reduced(e, np.array([0.998, 1.002]), mode)) == pytest.approx(0.3, rel=2e-3)


def test_slip_tube_close_to_published_approximation():
    x = np.linspace(0.4, 3.0, 20)
    approx = 1 / (0.74 * x + 0.61 * x**-0.5 - 0.35)
    assert en.slip_tube_reduced(x, 0.5) == pytest.approx(0.5 * approx, rel=0.025)


def test_crossover_limits():
    assert en.reduced(en.crossover(1.0, 1e-3), 2.0) == pytest.approx(1.0, rel=1e-3)
    n = 60.0
    assert en.reduced(en.crossover(1.0, n), 2.0) == pytest.approx(n / 2 / (2 - 2**0.5 + 1), rel=0.02)


def test_mooney_constants_recovers_line():
    assert en.mooney_constants(L, 0.3 + 0.2 / L) == pytest.approx((0.3, 0.2))
