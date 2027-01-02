import numpy as np
import pytest

from rti import linel as le

R1, R2, p, G = 0.02, 0.05, 0.3, 1.0
R = np.linspace(R1, R2, 2001)


def test_poisson_roundtrip():
    assert le.poisson(le.bulk_over_shear(0.49)) == pytest.approx(0.49)
    assert le.poisson(1e12) == pytest.approx(0.5)


@pytest.mark.parametrize("f", [le.tube_free, le.tube_fixed])
@pytest.mark.parametrize("K", [10.0, 2000.0])
def test_tube_satisfies_equilibrium_and_hooke(f, K):
    u, sr, st = f(R, R1, R2, p, G, K)
    du = np.gradient(u, R, edge_order=2)
    assert np.allclose(np.gradient(sr, R, edge_order=2) + (sr - st) / R, 0, atol=2e-2 * p / R1 * 0.05)
    lame = K - 2 * G / 3
    assert sr == pytest.approx(2 * G * du + lame * (du + u / R), abs=2e-3)
    assert st == pytest.approx(2 * G * u / R + lame * (du + u / R), abs=2e-3)
    assert sr[0] == pytest.approx(-p)


def test_boundary_conditions():
    assert le.tube_free(R2, R1, R2, p, G, 50)[1] == pytest.approx(0)
    assert le.tube_fixed(R2, R1, R2, p, G, 50)[0] == pytest.approx(0)
    assert le.sphere_free(R1, R1, R2, p, G)[1] == pytest.approx(-p)
    assert le.sphere_free(R2, R1, R2, p, G)[1] == pytest.approx(0)


def test_large_bulk_modulus_tends_to_incompressible():
    for f in (le.tube_free, le.tube_fixed):
        for a, b in zip(f(R, R1, R2, p, G, 1e7), f(R, R1, R2, p, G)):
            assert a == pytest.approx(b, abs=1e-6)


def test_sphere_equilibrium_and_volume():
    u, sr, st = le.sphere_free(R, R1, R2, p, G)
    assert np.allclose(u * R**2, u[0] * R1**2)
    residual = np.gradient(sr, R, edge_order=2) + 2 * (sr - st) / R
    assert np.abs(residual).max() < 1e-2 * p / R1


def test_disk_modulus_limits():
    assert le.disk_modulus(2, 1, 1e8) == pytest.approx(24, rel=1e-4)
    assert le.disk_modulus(500, 1, 2000) == pytest.approx(2000, rel=0.03)


def test_thermal_stress_free_expansion_is_stress_free():
    a, dT = 2.2e-4, 50
    assert np.allclose(le.stress(a * dT * np.eye(3), 0, 1.0, a, dT), 0)
