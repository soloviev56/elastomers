import numpy as np
import pytest

from rti import chains as ch


def test_freely_rotating_limits():
    theta = np.arccos(1 / 3)                      # валентный угол 109,47°
    assert ch.r2_freely_rotating(1, 1.0, theta) == pytest.approx(1.0)
    assert ch.r2_freely_rotating(2, 1.0, theta) == pytest.approx(2 + 2 / 3)
    assert ch.r2_freely_rotating(10**6, 1.0, theta) / 10**6 == pytest.approx(2.0, rel=1e-5)


def test_hindered_reduces_to_free_rotation():
    theta = 1.2
    q = np.cos(theta)
    assert ch.c_inf_hindered(theta, 0.0) == pytest.approx((1 + q) / (1 - q))


def test_wormlike_limits():
    lp = 1.0
    assert ch.r2_wormlike(1e-4, lp) == pytest.approx(1e-8, rel=1e-3)        # стержень
    assert ch.r2_wormlike(1e6, lp) / 1e6 == pytest.approx(2 * lp, rel=1e-5)  # клубок


def test_inverse_langevin():
    for x in (0.01, 0.3, 0.5, 0.9, 0.99):
        assert float(ch.langevin(ch.inverse_langevin(x))) == pytest.approx(x, rel=1e-9)
    assert ch.inverse_langevin(0.0) == 0.0
    assert ch.inverse_langevin(1e-3) == pytest.approx(3e-3, rel=1e-5)
    with pytest.raises(ValueError):
        ch.inverse_langevin(1.0)


def test_kuhn():
    b, N = ch.kuhn_from_r2(20.0, 10.0)
    assert (b, N) == (2.0, 5.0)


def test_simulated_freely_jointed():
    rng = np.random.default_rng(1)
    R = ch.end_to_end(ch.freely_jointed_bonds(20_000, 50, rng))
    assert (R**2).sum(axis=1).mean() == pytest.approx(50, rel=0.03)


def test_simulated_freely_rotating_and_bond_angle():
    rng = np.random.default_rng(2)
    theta = np.arccos(1 / 3)
    u = ch.rotating_bonds(10_000, 40, theta, rng)
    cosang = (u[:, 1:] * u[:, :-1]).sum(axis=2)
    assert np.allclose(cosang, 1 / 3)
    r2 = (ch.end_to_end(u) ** 2).sum(axis=1).mean()
    assert r2 == pytest.approx(ch.r2_freely_rotating(40, 1.0, theta), rel=0.03)


def test_trans_planar_zigzag():
    rng = np.random.default_rng(0)
    u = ch.rotating_bonds(3, 6, 1.2, rng, phi_sampler=lambda s, r: np.zeros(s))
    assert np.allclose(u[:, 3], u[:, 1])           # зигзаг: u_{i+2} = u_i


def test_gyration_radius_rod():
    bonds = np.zeros((1, 10, 3))
    bonds[0, :, 0] = 1.0                           # стержень длины 10, 11 атомов
    x = np.arange(11.0)
    assert ch.gyration_radius2(bonds)[0] == pytest.approx(((x - x.mean())**2).mean())
