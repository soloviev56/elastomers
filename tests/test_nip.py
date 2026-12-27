import numpy as np
import pytest
from rti import calendering as cal
from rti import nip


def test_symmetric_matches_gaskell():
    m, R, H0, U = 1e4, 0.3, 4e-4, 0.4
    r = nip.solve_nip(m, 1.0, R, H0, U, rho2=-2.0, N=2001)
    lam = cal.newton_lambda(-2.0)
    assert r.lam == pytest.approx(lam, rel=1e-4)
    assert r.force == pytest.approx(3 * m * U * R / (4 * H0) * cal.newton_force(lam, -2.0) * np.sqrt(1), rel=1e-3)
    # мощность — Тадмор и Гогос, ур. 10.5-23, 10.5-24
    f = (1 - lam**2) * (np.arctan(lam) + np.arctan(2)) - (lam + 2) * (1 + 2 * lam) / 5
    assert r.power == pytest.approx(3 * m * U**2 * np.sqrt(2 * R / H0) * f, rel=1e-3)


def test_power_law_matches():
    m, n, R, H0, U = 1e5, 0.2, 0.355, 4e-4, 0.5
    r = nip.solve_nip(m, n, R, H0, U, rho2=-3.0, N=2001)
    lam = cal.power_lambda(-3.0, n)
    assert r.lam == pytest.approx(lam, rel=1e-3)
    F = np.sqrt(2 * R * H0) * cal.power_scale(m, n, U, R, H0) * cal.power_force(lam, -3.0, n)
    assert r.force == pytest.approx(F, rel=2e-3)


def test_friction_newtonian_and_shear_thinning():
    a = nip.solve_nip(1e4, 1.0, 0.3, 4e-4, 0.5, 0.5)
    b = nip.solve_nip(1e4, 1.0, 0.3, 4e-4, 0.4, 0.6)
    assert b.force == pytest.approx(a.force, rel=1e-6) and b.power > a.power
    c = nip.solve_nip(1e5, 0.2, 0.3, 4e-4, 0.5, 0.5)
    d = nip.solve_nip(1e5, 0.2, 0.3, 4e-4, 0.4, 0.6)
    assert d.force < c.force and d.power > c.power


def test_power_equals_dissipation():
    m, n, R, H0, u1, u2 = 1e5, 0.3, 0.3, 4e-4, 0.4, 0.6
    r = nip.solve_nip(m, n, R, H0, u1, u2, N=1201)
    h = H0 * (1 + r.rho**2)
    q = H0 * (1 + r.lam**2) * (u1 + u2)
    e = np.linspace(-1, 1, 801)
    d = []
    for x in h:
        A, B = nip.wall_stresses((u2 - u1) / x, (u1 + u2 - q / x) / x, n)
        d.append(m * np.trapezoid(np.abs(A + B * e) ** (1 + 1 / n), e) * x)
    assert np.trapezoid(d, r.rho) * np.sqrt(2 * R * H0) == pytest.approx(r.power, rel=2e-3)


def test_deflection_beam():
    # численное интегрирование балки: M'' = −q на бочке, шейки a
    q, W, a = 3e5, 1.8, 0.4
    EI, GA = nip.roll_stiffness(0.71)
    z = np.linspace(0, W / 2, 20001)
    M = q * W * a / 2 + q * W**2 / 8 - q * z**2 / 2
    Q = q * z
    dz = z[1] - z[0]
    slope = np.concatenate([[0], np.cumsum((M[1:] + M[:-1]) / 2) * dz]) / EI + Q / GA
    y = np.concatenate([[0], np.cumsum((slope[1:] + slope[:-1]) / 2) * dz])
    assert nip.deflection(0, q, W, a, EI, GA) == pytest.approx(y[-1], rel=1e-5)
    assert nip.deflection(W / 2, q, W, a, EI, GA) == pytest.approx(0, abs=1e-15)


def test_crossing():
    e = nip.crossing_for(1e-4, 0.355)
    assert nip.crossing_gap(0.9, e, 1.8, 0.355) == pytest.approx(1e-4)
    assert e**2 / (4 * 0.355) == pytest.approx(1e-4, rel=1e-3)
