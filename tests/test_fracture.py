import numpy as np
import pytest

from rti import fracture as fr


def test_cut_strip_k_limits():
    k = fr.cut_strip_k([1.01, 2.0], nx=30, ny=24, n_cut=13)
    assert k[0] == pytest.approx(1.1215**2 * np.pi, rel=0.06)     # линейная теория
    assert k[1] == pytest.approx(fr.edge_cut_k(2.0), rel=0.06)


def test_small_strain_griffith():
    C1, T, c = 0.5e6, 0.5, 1e-3                                   # E = 6C₁
    lam = fr.critical_stretch(T, c, C1)
    assert lam - 1 == pytest.approx(np.sqrt(T / (np.pi * c * 6 * C1)), rel=0.02)


def test_specimens():
    assert fr.trouser_energy(10, 2e-3) == pytest.approx(1e4)
    U = fr.energy_density(1.5, "PS", 1e5, 2e5)
    assert U == pytest.approx(3e5 * (1.5 - 1 / 1.5) ** 2)
    assert fr.pure_shear_energy(U, 0.02) == pytest.approx(0.02 * U)


def test_static_lifetime_matches_integration():
    from scipy.integrate import quad
    B, beta, q = 1e-12, 3.0, 1e6
    num = quad(lambda c: 1 / (B * (q * c) ** beta), 1e-3, 5e-3)[0]
    assert fr.static_lifetime(1e-3, q, B, beta, 5e-3) == pytest.approx(num)


def test_rate_laws():
    assert fr.gent_ratio(1.0, 0.0) == pytest.approx(2.5e4 + 1)
    par = (-3.13, 7.35, 6.0, 2.2)
    slow = fr.duncan_energy(1e-4, *par)
    assert 10 ** par[0] * slow ** par[1] == pytest.approx(1e-4, rel=0.01)
    assert fr.duncan_energy(1e5, *par) > par[2]
