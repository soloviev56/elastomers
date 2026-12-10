from pathlib import Path

import numpy as np
import pytest

from rti import cure_scheme as cs

DATA = Path(__file__).resolve().parents[1] / "data" / "cure" / "karkas_145.csv"


def _normalize(M):
    M = M - np.min(M)
    for i in range(int(np.argmin(M))):
        M[i] = 0.0
    return M / np.max(M)


def test_reproduces_user_fit_145c():
    d = np.loadtxt(DATA, skiprows=1)
    t, Mn = d[:, 0], _normalize(d[:, 1])
    sol = cs.simulate(t, 0.0, k=cs.K_FITTED_145)
    xin = sol["xi_cross"] / sol["xi_cross"].max()
    rmse = float(np.sqrt(np.mean((xin - Mn) ** 2)))
    assert rmse < 0.08


def test_crosslink_builds_then_destruction_grows():
    t = np.linspace(0, 4000, 400)
    sol = cs.simulate(t, 150.0, **cs.ARRHENIUS_SETS["set1"])
    xi, de = sol["xi_cross"], sol["xi_destr"]
    assert xi[0] == pytest.approx(0.0)
    assert np.all(np.isfinite(xi)) and np.all(xi >= 0)
    assert xi.max() > 0
    assert de[-1] > 0
    # деструкция накапливается монотонно
    assert np.all(np.diff(de) >= -1e-12)


def test_higher_temperature_faster_initial_rate():
    t = np.linspace(0, 1500, 400)
    a = cs.simulate(t, 140.0, **cs.ARRHENIUS_SETS["set1"])["xi_cross"]
    b = cs.simulate(t, 170.0, **cs.ARRHENIUS_SETS["set1"])["xi_cross"]
    # при более высокой T сшивание идёт быстрее на ранней стадии
    assert np.interp(300.0, t, b) > np.interp(300.0, t, a)


def test_profile_length_mismatch():
    with pytest.raises(ValueError):
        cs.simulate_profile(np.array([0.0, 1.0, 2.0]), np.array([150.0, 150.0]))
