import numpy as np
import pytest

from rti import polymerization as pm


def test_steady_state_balance():
    Ri, kt = 1e-8, 3.6e7
    R = pm.steady_radicals(Ri, kt)
    assert 2 * kt * R**2 == pytest.approx(Ri)


def test_kinetic_chain_length_definition():
    kp, M, Ri, kt = 176.0, 5.0, 7.2e-9, 3.6e7
    nu = pm.kinetic_chain_length(kp, M, Ri, kt)
    assert nu == pytest.approx(kp * M / (2 * np.sqrt(kt * Ri / 2)))


def test_xn_limits():
    assert pm.xn_from_nu(100, 1.0) == pytest.approx(200)
    assert pm.xn_from_nu(100, 0.0) == pytest.approx(100)


def test_mayo_and_regulator():
    assert pm.mayo(1e5, 3.0, 0.0) == pytest.approx(1e5)
    assert 1 / pm.mayo(1e5, 3.0, 1e-3) == pytest.approx(1e-5 + 3e-3)
    assert pm.regulator_left(0.5, 1.0) == pytest.approx(0.5)
    assert pm.regulator_left(0.0, 3.0) == pytest.approx(1.0)


def test_smith_ewart():
    N = 1e18
    assert pm.smith_ewart_radicals(N) == pytest.approx(0.5e18 / 6.02214076e23)
    # частота входа 0,01 с⁻¹ ⇒ X_n = k_p[M]/0,01
    Ri = 0.01 * N / 6.02214076e23
    assert pm.smith_ewart_xn(100.0, 5.0, Ri, N) == pytest.approx(5e4)


def test_mwd_dispersity():
    rng = np.random.default_rng(0)
    p = 1 - 1e-3
    xn, xw = pm.averages(pm.chain_lengths_mc(p, 200_000, rng))
    assert xw / xn == pytest.approx(2.0, rel=0.02)
    xn, xw = pm.averages(pm.chain_lengths_mc(p, 200_000, rng, combination=True))
    assert xw / xn == pytest.approx(1.5, rel=0.02)


def test_arrhenius():
    assert pm.arrhenius(1.0, 0.0, 300.0) == 1.0
    k1, k2 = pm.arrhenius(1e8, 40e3, 300.0), pm.arrhenius(1e8, 40e3, 310.0)
    assert np.log(k2 / k1) == pytest.approx(40e3 / 8.314462618 * (1 / 300 - 1 / 310))
