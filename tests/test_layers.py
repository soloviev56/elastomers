import numpy as np
import pytest

from rti import layers as la


@pytest.mark.parametrize("Phi", [0.1, 0.5, 1, 3, 10])
def test_flat_formulas_within_7_percent(Phi):
    assert la.disk(Phi) == pytest.approx(la.solve_flat("disk", Phi)[0], rel=0.065)
    assert la.strip(Phi) == pytest.approx(la.solve_flat("strip", Phi)[0], rel=0.065)


def test_ring_factor_limits():
    assert la.ring_factor(0.999) == pytest.approx(4, rel=1e-3)
    assert la.ring_factor(1e-300) == pytest.approx(6, rel=3e-3)
    assert 4 + la.ring_factor(0.5) * 4 == pytest.approx(la.solve_flat("ring", 2, 0.5)[0], rel=0.03)


def test_sphere_exact():
    for R1 in (1.0, 2.0, 2.7):
        assert la.solve_sphere(R1, 3.0, closed=True)[0] == pytest.approx(la.sphere_axial(R1, 3.0), rel=1e-3)
        assert la.solve_sphere(R1, 3.0, "torsion")[0] == pytest.approx(la.sphere_torsion(R1, 3.0), rel=1e-3)


def test_thin_sphere_limit():
    R1, R2 = 1.0, 1.01
    assert la.sphere_axial(R1, R2) == pytest.approx(4 * np.pi * 1.005**4 / 0.01**3, rel=2e-3)


def test_cone():
    flat = la.solve_flat("disk", 5)[0]
    assert la.solve_cone(0, 10, 0)[0] == pytest.approx(flat, rel=2e-3)
    assert la.cone(la.disk(5), 45) == pytest.approx(la.solve_cone(0, 10, 45)[0], rel=0.06)


def test_corner_exponent():
    assert la.corner_exponent(90) == pytest.approx(0.5946, abs=1e-4)
    assert la.corner_exponent(45) == pytest.approx(1)
    assert la.corner_exponent(60) < 1


def test_compressible_disk():
    assert la.disk_bessel(20, 1, 2000) == pytest.approx(la.solve_flat("disk", 20, K=2000)[0], rel=0.02)
