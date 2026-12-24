import numpy as np
import pytest

from rti import rheometry as rh, scorch


def test_life_matches_step_rule():
    """Ступенчатая история: интеграл совпадает с суммой по стадиям."""
    t = np.r_[np.linspace(0, 5, 500), np.linspace(5 + 1e-9, 9, 500)]
    T = np.r_[np.full(500, 100.0), np.full(500, 115.0)]
    D = scorch.life_used(t, T, 20.0, 120.0, 1e5)[-1]
    assert D == pytest.approx(rh.scorch_consumed([(5, 100), (4, 115)], 20.0, 120.0, 1e5), rel=1e-6)


def test_life_reaches_one_at_scorch_time():
    t = np.linspace(0, 20, 50)
    assert scorch.life_used(t, np.full(50, 120.0), 20.0, 120.0, 9e4)[-1] == pytest.approx(1)


def test_isothermal_correction_limits():
    assert scorch.isothermal_scorch(10, 135, 25, 1e-4, 1e5) == pytest.approx(10, rel=1e-3)
    slow = scorch.isothermal_scorch(10, 135, 25, 1.0, 1e5)
    assert 0 < slow < 10


def test_energy_recovered():
    """Прямая задача: времена с прогревом при известной E → обратная даёт ту же E."""
    from scipy.optimize import brentq
    E, tau = 1.1e5, 0.9
    ti = {120: 25.0, 135: 25.0 / np.exp(E / rh.R_GAS * (1 / 393.15 - 1 / 408.15))}
    tm = {T: brentq(lambda x: scorch.isothermal_scorch(x, T, 25, tau, E) - v, v, v + 20) for T, v in ti.items()}
    assert scorch.scorch_energy(tm[120], 120, tm[135], 135, 25, tau) == pytest.approx(E, rel=1e-3)


def test_recycling_monte_carlo():
    rng = np.random.default_rng(1)
    n = rng.geometric(1 - 0.4, 400_000)
    assert np.mean(0.3 + 0.2 * n >= 1) == pytest.approx(float(scorch.scorched_fraction(0.4, 0.3, 0.2)), rel=0.03)
