import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rti import silane as si


def test_dose_inverts_density():
    d = si.surface_density(8, 538.9, 70, 175)
    assert si.dose(d, 538.9, 70, 175) == pytest.approx(8)
    assert si.surface_density(16, 538.9, 70, 175) == pytest.approx(2 * d)


def test_hold_time_inverts_conversion():
    assert si.conversion(si.hold_time(0.9, 0.17), 0.17) == pytest.approx(0.9)


def test_history_matches_isothermal_and_sums_stages():
    t = np.linspace(0, 10, 50)
    x = si.history_conversion(t, np.full(50, 150.0), 0.122, 47e3, 140)
    assert x[-1] == pytest.approx(si.conversion(10, si.rate(150, 0.122, 47e3, 140)))
    assert np.all(np.diff(x) > 0)


def test_ethanol_matches_ode():
    ka, kb = 0.122, 0.008
    s = solve_ivp(lambda t, y: [-ka * y[0], ka * y[0] - kb * y[1]], (0, 60), [1, 0], rtol=1e-9, atol=1e-11)
    a, b = s.y[:, -1]
    assert si.ethanol(60, ka, kb) == pytest.approx(2 * (1 - a) + 2 * (1 - a - b), rel=1e-6)
    assert si.ethanol(1e5, ka, kb) == pytest.approx(4)
