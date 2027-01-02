import numpy as np
import pytest

from rti import bush as b


def test_torsion_numerical_equals_exact():
    for L in (0.5, 4):
        assert b.solve("torsion", 1, 2, L, 1)[1] == pytest.approx(b.torsion(1, 2, L, 1), rel=1e-4)


@pytest.mark.parametrize("a", [1.3, 2.0, 3.0])
@pytest.mark.parametrize("ratio", [0.5, 1.0, 4.0])
def test_radial_formula_within_5_percent(a, ratio):
    L = ratio * (1 + a)
    assert b.radial(1, a, L, 1) == pytest.approx(b.solve("radial", 1, a, L, 1)[1], rel=0.05)
    assert b.radial(1, a, L, 1, 2000) == pytest.approx(b.solve("radial", 1, a, L, 1, 2000)[1], rel=0.05)


def test_axial_end_correction():
    for a, L in ((1.3, 1.0), (2.0, 1.5), (3.0, 2.0)):
        assert b.axial(1, a, L, 1, 0.22) == pytest.approx(b.solve("axial", 1, a, L, 1)[1], rel=0.01)


def test_tilt_formula_for_long_bushes():
    for a in (1.3, 2.0):
        assert b.tilt(1, a, 2 * (1 + a), 1) == pytest.approx(b.solve("tilt", 1, a, 2 * (1 + a), 1)[1], rel=0.03)


def test_plane_limit_matches_lavendel():
    al = 0.5                                                  # Лавендел, с. 56: e = P/(4πGl)·(...)
    bracket = (al - 1 / al) / (al + 1 / al) - np.log(al)
    assert b.radial_plane(1, 2, 1) == pytest.approx(4 * np.pi / bracket)


def test_ring_seal_is_continuous_and_has_unit_slope_at_wall():
    p = np.linspace(0, 1, 20001)
    s, touch = b.ring_seal(p, 12, 22, 1.3, 0.2, 0.142)
    assert np.abs(np.diff(s)).max() < 1.01 * (p[1] - p[0])
    assert touch.any() and not touch[0]
    assert np.diff(s)[touch[:-1]] == pytest.approx(-(p[1] - p[0]))
    assert s[0] == pytest.approx(-3 * 1.3 * 0.2)
    assert b.seal_stress_r(0.1, 22, 12, 22, 1.3, 0.2, 0.142) == pytest.approx(0)
    assert b.seal_stress_r(0.9, 22, 12, 22, 1.3, 0.2, 0.142) < 0           # прижато к стенке
