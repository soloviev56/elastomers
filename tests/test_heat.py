import numpy as np
import pytest

from rti import heat


def test_plate_initial_and_final():
    L, a, T0, T1 = 0.0125, 1e-7, 20.0, 150.0
    xc = np.array([L / 2])
    assert heat.plate_temperature(xc, 0.0, L, a, T0, T1)[0] == pytest.approx(T0)
    assert heat.plate_temperature(xc, 1e6, L, a, T0, T1)[0] == pytest.approx(T1, abs=1e-2)


def test_plate_center_between_limits():
    L, a, T0, T1 = 0.0125, 1e-7, 20.0, 150.0
    Tc = float(heat.plate_temperature(np.array([L / 2]), 30.0, L, a, T0, T1)[0])
    assert T0 < Tc < T1


def test_cylinder_initial_and_final():
    R, a, T0, T1 = 0.012, 1e-7, 20.0, 150.0
    r0 = np.array([0.0])
    assert heat.cylinder_temperature(r0, 0.0, R, a, T0, T1)[0] == pytest.approx(T0)
    assert heat.cylinder_temperature(r0, 1e6, R, a, T0, T1)[0] == pytest.approx(T1, abs=0.2)


def test_plate_center_profile_monotonic_heating():
    L, a, T0, T1 = 0.0125, 1e-7, 20.0, 150.0
    t = np.array([0.0, 10.0, 30.0])
    T = heat.plate_center_temperature(t, L, a, T0, T1)
    assert T[0] == pytest.approx(T0)
    assert T[0] <= T[1] <= T[2]
