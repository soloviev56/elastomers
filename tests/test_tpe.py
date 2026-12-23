import numpy as np
import pytest
import sympy as sp

from rti import tpe


def test_lamellar_period_minimizes_energy():
    N, chi, b = 600.0, 0.07, 0.6
    F = lambda D: 2 * N * b * np.sqrt(chi / 6) / D + np.pi**2 * D**2 / (32 * N * b**2)
    D = tpe.lamellar_period(N, chi, b)
    assert F(D) < min(F(0.99 * D), F(1.01 * D))
    assert tpe.lamellar_period(8 * N, chi, b) == pytest.approx(4 * D)


def test_prefactor():
    D, N, b, x = sp.symbols("D N b chi", positive=True)
    F = 2 * N * b * sp.sqrt(x / 6) / D + sp.pi**2 * D**2 / (32 * N * b**2)
    s = sp.solve(sp.diff(F, D), D)
    val = [v for v in s if v.is_real or v.is_positive][0].subs({N: 600, b: 0.6, x: 0.07}).evalf()
    assert float(val) == pytest.approx(tpe.lamellar_period(600, 0.07, 0.6))


def test_geometry():
    # шары касаются при плотности упаковки ОЦК π√3/8
    assert tpe.sphere_gap(10, np.pi * np.sqrt(3) / 8) == pytest.approx(0, abs=1e-9)
    assert tpe.blocks_per_domain(20, 1e4) == pytest.approx(8 * tpe.blocks_per_domain(10, 1e4))


def test_hard_segments():
    n = np.arange(1, 2000)
    p = tpe.hard_segment_distribution(6 / 7, n)
    assert p.sum() == pytest.approx(1)
    assert (n * p).sum() == pytest.approx(7)


def test_modulus_and_fraction():
    assert tpe.network_modulus(1900, 0.9, 298.15) == pytest.approx(1.17e6, rel=0.01)
    assert tpe.volume_fraction(0.5, 1, 1) == 0.5
    assert tpe.chi_ps_pb(300) > tpe.chi_ps_pb(500)
