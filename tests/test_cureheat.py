import numpy as np
import pytest
from scipy.constants import R

from rti import cureheat as ch
from rti import heat

A_TH = 0.285 / (1120 * 1495)
MOLD = lambda t: (160.0, np.inf)


@pytest.mark.parametrize("shape", ["plate", "cylinder", "sphere"])
def test_center_against_series(shape):
    size, t = 0.03, 600.0
    res = ch.heat_and_cure(size, t, MOLD, shape=shape, dt=1.0)
    if shape == "plate":
        exact = float(heat.plate_center_temperature(np.array([t]), size, A_TH, 20.0, 160.0)[0])
    elif shape == "cylinder":
        exact = float(heat.cylinder_temperature(np.array([0.0]), t, size / 2, A_TH, 20.0, 160.0)[0])
    else:
        exact = 160 - 140 * ch.sphere_center_ratio(A_TH * t / (size / 2) ** 2)
    assert res["T"][-1, 0] == pytest.approx(exact, abs=0.4)


def test_isothermal_part_follows_master_curve():
    res = ch.heat_and_cure(0.002, 480.0, MOLD, T0=160.0, t50=240.0, n=3.9)
    assert np.allclose(res["teq"][-1], 480.0)
    assert res["alpha"][-1, 0] == pytest.approx(ch.isayev_deng(2.0, 3.9))


def test_equivalent_time_two_steps():
    t = np.array([0.0, 60.0, 60.0, 120.0])
    T = np.array([150.0, 150.0, 160.0, 160.0])
    k = np.exp(-1e5 / R * (1 / 433.15 - 1 / 423.15))
    assert ch.equivalent_time(t, T, 150.0, 1e5)[-1] == pytest.approx(60 + 60 * k)


def test_adiabatic_heat_balance():
    # теплоизолированная деталь нагревается ровно на dH·α/cp
    res = ch.heat_and_cure(0.02, 1200.0, lambda t: (20.0, 1e-12), T0=160.0, dH=15e3)
    rise = res["T"][-1, :-1].mean() - 160.0
    assert rise == pytest.approx(15e3 / 1495 * res["mean"][-1], rel=0.03)
