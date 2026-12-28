import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rti import cure, reversion as rv


@pytest.mark.parametrize("r, s", [(0.05, 0.3), (0.4, 0.0), (1.0, 0.5), (2.0, 0.2)])
def test_density_solves_kinetics(r, s):
    rhs = lambda t, y: [-y[0], y[0] - r * y[1], s * r * y[1]]
    th = np.linspace(0, 15, 40)
    y = solve_ivp(rhs, (0, 15), [1, 0, 0], t_eval=th, rtol=1e-10, atol=1e-12).y
    assert rv.density(th, r, s) == pytest.approx(y[1] + y[2], abs=1e-7)


def test_limits():
    th = np.linspace(0, 20, 50)
    assert rv.density(th, 0.1) == pytest.approx(cure.reversion_degree(th, 1.0, 0.1))
    assert rv.density(th, 0.1, 1.0) == pytest.approx(1 - np.exp(-th))
    assert rv.density(1e4, 0.1, 0.3) == pytest.approx(0.3)
    assert np.isinf(rv.theta_max(0.1, 1.0)) and rv.density_max(0.1, 1.0) == 1


def test_maximum():
    for r, s in ((0.05, 0.3), (0.5, 0.0), (1.0, 0.0), (0.3, 0.8)):
        th = np.linspace(0, 60, 600001)
        x = rv.density(th, r, s)
        assert rv.theta_max(r, s) == pytest.approx(th[x.argmax()], abs=2e-3)
        assert rv.density_max(r, s) == pytest.approx(x.max(), abs=1e-7)
    assert rv.density_max(0.1) == pytest.approx(0.1 ** (0.1 / 0.9))


def test_levels():
    top = rv.density_max(0.1, 0.3)
    assert rv.density(rv.theta_rise(0.1, 0.3), 0.1, 0.3) == pytest.approx(0.9 * top)
    assert rv.density(rv.theta_loss(0.1, 0.3), 0.1, 0.3) == pytest.approx(0.95 * top)
    assert np.isinf(rv.theta_loss(0.1, 0.99))
    assert rv.effective_share(0.3, 0.5) == pytest.approx(0.65)


def test_fit_recovers_share():
    t = np.linspace(0, 30, 200)
    M = 0.6 + 2.5 * rv.density(2.0 * (t - 1.5), 0.05, 0.4)
    p, rms, _ = rv.fit_torque(t, M, p0=[1.2, 1.5, 0.05, 0.6, 2.2, 0.2])
    assert p[5] == pytest.approx(0.4, abs=1e-3) and rms < 1e-6
    assert rv.fit_torque(t, M, stable=False)[1] > 0.01
