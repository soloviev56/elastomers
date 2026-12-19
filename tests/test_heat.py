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


def test_plate_center_ratio_conv():
    from rti.heat import plate_center_ratio_conv, plate_center_temperature
    L, a, k = 0.02, 1e-7, 0.2
    t = 1500.0
    # при h → ∞ совпадает с решением для постоянной температуры поверхности
    th_inf = plate_center_ratio_conv(t, L, a, k, 1e9)
    T = plate_center_temperature(np.array([t]), L, a, 20.0, 120.0)[0]
    assert th_inf == pytest.approx((120.0 - T) / 100.0, abs=1e-6)
    # в начальный момент θ = 1, конечный h замедляет нагрев
    assert plate_center_ratio_conv(1e-3, L, a, k, 10.0) == pytest.approx(1.0, abs=1e-3)
    assert plate_center_ratio_conv(t, L, a, k, 10.0) > th_inf
