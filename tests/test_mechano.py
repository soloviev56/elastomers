import numpy as np
import pytest

from rti import mechano as mc
from rti import mwd


def grid(per=20, lo=1e4, octaves=10):
    return lo * 2 ** (np.arange(per * octaves + 1) / per)


def start(M, Mn=3e5, k=0.5):
    w = mwd.schulz_zimm_w(M, Mn, k) * M
    return w / w.sum()


def test_tension():
    # численное сложение трения звеньев против формулы
    N = 10000
    s = (np.arange(N // 2) + 0.5) * mc.L_UNIT
    assert mc.mid_tension(N * mc.M_UNIT, 100) == pytest.approx((mc.ZETA_NR * 100 * s).sum(), rel=1e-6)
    assert mc.mass_for_tension(mc.mid_tension(4e5, 300), 300) == pytest.approx(4e5)


def test_bond():
    F = mc.breaking_force(1.0, 298)
    assert mc.bond_lifetime(F, 298) == pytest.approx(1.0)
    assert 3e-9 < F < 6e-9
    assert mc.mean_chain_force(1e6) < F / 1e3


def test_mean_mass_matches_population():
    """Все цепи длиннее предела и ещё не поделились до него: формула для M_n точна."""
    M = grid(20, 1e4, 10)
    w = np.zeros_like(M); w[-1] = 1
    t = np.array([0.0, 0.002, 0.005])
    W = mc.degrade(M, w, t, Mlim=2e4, k=1.0)
    Mn = [mwd.averages_from_mass(x, M)[0] for x in np.clip(W, 0, None)]
    assert Mn == pytest.approx(mc.mean_mass(t, M[-1], 2e4, 1.0), rel=1e-4)


def test_mwd_width():
    M = grid(); w = start(M); t = [0, 1.0, 5.0]
    mid = mc.degrade(M, w, t, Mlim=1e5, k=1.0)
    assert mid.sum(axis=1) == pytest.approx(1, abs=1e-6)
    d = [np.divide(*mwd.averages_from_mass(np.clip(x, 0, None), M)[1::-1]) for x in mid]
    assert d[0] > d[1] > d[2]
    # цепи короче предела не тронуты
    small = M < 0.49e5
    assert mid[-1][small] == pytest.approx(w[small], rel=1e-4)


def test_random_tends_to_two():
    M = grid(20, 1e2, 16); w = np.zeros_like(M); w[-1] = 1
    x = mc.degrade(M, w, [0, 300.0], mode="random", k=1.0)[-1]
    Mn, Mw, _ = mwd.averages_from_mass(np.clip(x, 0, None), M)
    assert x.sum() == pytest.approx(1, abs=1e-6) and Mw / Mn == pytest.approx(2, abs=0.06)


def test_temperature_minimum():
    T = np.linspace(290, 440, 301)
    tot = sum(mc.overall_rate(T))
    i = tot.argmin()
    assert 0 < i < 300 and tot[0] > tot[i] < tot[-1]
