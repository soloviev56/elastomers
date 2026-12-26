import numpy as np
import pytest

from rti import recycling as rc


def test_sol_roundtrip_and_gel_point():
    g = np.array([0.6, 1, 3, 10])
    assert rc.crosslink_index(rc.sol(g)) == pytest.approx(g)
    assert rc.sol(0.4) == 1 and rc.crosslink_index(1.0) == pytest.approx(0.5)


def test_horikx_limits():
    assert rc.loss_chain(0.1, 0.1) == pytest.approx(0) and rc.loss_crosslink(0.1, 0.1) == pytest.approx(0)
    s = np.array([0.2, 0.4, 0.8])
    assert np.all(rc.loss_crosslink(s, 0.1) > rc.loss_chain(s, 0.1))
    assert rc.loss_chain(1.0, 0.1) == rc.loss_crosslink(1.0, 0.1) == 1


def test_decode_recovers_pure_cases():
    s, s0 = 0.25, 0.1
    x, z = rc.decode(s, 1 - rc.loss_crosslink(s, s0), s0)
    assert z == pytest.approx(0, abs=1e-12) and x > 0
    x, z = rc.decode(s, 1 - rc.loss_chain(s, s0), s0)
    assert x == pytest.approx(0, abs=1e-12) and z > 0


def test_simulation_matches_theory():
    assert rc.simulate(3.0) == pytest.approx(float(rc.sol(3.0)), abs=0.015)
    # половина сшивок и половина разрыва на цепь: γ = 3·0,5/1,5 = 1
    assert rc.simulate(3.0, 0.5, 0.5) == pytest.approx(float(rc.sol(1.0)), abs=0.03)


def test_grinding():
    assert rc.grinding_energy(0.5e-3, 10) == pytest.approx(52.2, abs=0.1)
