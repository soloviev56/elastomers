import numpy as np
import pytest

from rti import curecycle as cc
from rti import reversion

MIX = cc.Mix(k=5e-3, k_r=6e-4, t_ind=130.0, s=0.4, E=1e5, E_r=2e5)


def test_isothermal_matches_formula():
    t = np.linspace(0, 3000, 151)
    x = cc.cure_history(t, np.full(151, 160.0), MIX)[:, 0]
    exact = reversion.density(5e-3 * (t - 130), 0.12, 0.4)
    assert np.allclose(x, exact, atol=1e-9)


def test_step_size_independence():
    t = lambda n: np.linspace(0, 3000, n)
    T = lambda t: 120 + 50 * np.sin(np.pi * t / 3000)
    a, b = (cc.cure_history(t(n), T(t(n)), MIX)[-1, 0] for n in (151, 3001))
    assert a == pytest.approx(b, abs=2e-3)


def test_plate_heating_against_series():
    L, tm = 0.04, 1200.0
    r = cc.plate(L, [(160, tm)], MIX, cool=0, cells=40, dt=4.0)
    p = np.arange(0, 20); mu = np.pi * (p + 0.5)
    Fo = MIX.a * tm / (L / 2)**2
    theta = (2 * (-1.0)**p / mu * np.exp(-mu**2 * Fo)).sum()
    assert r["T"][-1, 0] == pytest.approx(160 - 140 * theta, abs=0.5)
    assert r["T"][-1, -1] == 160 and r["t_mold"] == tm


def test_cooling_conserves_heat():
    """Без теплоотдачи средняя температура после выемки не меняется."""
    r = cc.plate(0.04, [(160, 900)], MIX, cool=2000, h_air=1e-9)
    i = np.searchsorted(r["t"], 900)
    assert r["T"][-1, :-1].mean() == pytest.approx(r["T"][i, :-1].mean(), abs=1e-3)


def test_best_density_and_quality():
    assert MIX.best(140) > MIX.best(170)
    r = cc.plate(0.01, [(145, 1500)], MIX, dt=15)
    assert 0.9 < cc.quality(r, MIX.best(145)) < 1.05
