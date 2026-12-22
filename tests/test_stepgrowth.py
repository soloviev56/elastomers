import numpy as np
import pytest

from rti import stepgrowth as sg


def test_carothers_limits():
    assert sg.carothers_dp(0.99) == pytest.approx(100)
    assert sg.carothers_dp(1.0, 0.95) == pytest.approx(39)      # (1+r)/(1−r)


def test_flory_distribution_moments():
    x, p = np.arange(1, 5000), 0.98
    assert sg.flory_number(x, p).sum() == pytest.approx(1, abs=1e-9)
    assert sg.flory_weight(x, p).sum() == pytest.approx(1, abs=1e-9)
    xn = (x * sg.flory_number(x, p)).sum()
    xw = (x * sg.flory_weight(x, p)).sum()
    assert xn == pytest.approx(1 / (1 - p), rel=1e-6)
    assert xw / xn == pytest.approx(1 + p, rel=1e-6)


def test_gel_points_glycerol_diacid():
    # глицерин (2 моль) + двухосновная кислота (3 моль): Шур, 1981, с. 73
    f = sg.mean_functionality([2, 3], [3, 2])
    assert f == pytest.approx(2.4)
    assert sg.gel_point_carothers(f) == pytest.approx(0.833, abs=5e-4)
    assert sg.gel_point_flory_stockmayer(3) == pytest.approx(0.707, abs=5e-4)


def test_simulation_matches_carothers():
    rng = np.random.default_rng(0)
    for r in (1.0, 0.9):
        nb = 60_000
        _, dp = sg.simulate([(int(r * nb), 2, 0, 1), (nb, 0, 2, 1)], 0.95, rng)
        assert dp.mean() == pytest.approx(sg.carothers_dp(0.95, r), rel=0.03)


def test_simulation_gel_point():
    rng = np.random.default_rng(1)
    pc = sg.gel_point_flory_stockmayer(3)
    units = [(40_000, 3, 0, 1), (60_000, 0, 2, 1)]
    below = sg.simulate(units, pc - 0.03, rng)[0]
    above = sg.simulate(units, pc + 0.03, rng)[0]
    assert below.max() / below.sum() < 0.02
    assert above.max() / above.sum() > 0.2
