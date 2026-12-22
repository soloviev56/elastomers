import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rti import radiation as rad


def test_yield_unit():
    # 1 акт/100 эВ = 0,1036 мкмоль/Дж
    assert rad.MOL_PER_J == pytest.approx(1.0364e-7, rel=1e-4)


def test_constant_of_charlesby_pinner():
    # табличная запись: 4,82·10⁶/(G_x·M_n·D[кГр])
    assert rad.charlesby_pinner_rhs(1e3, 1.0, 0.0, 1.0) == pytest.approx(4.82e6, rel=2e-3)


def test_gel_dose_is_where_sol_reaches_one():
    Dg = rad.gel_dose(1.3, 0.73, 51e3)
    assert rad.charlesby_pinner_rhs(Dg, 1.3, 0.73, 51e3) == pytest.approx(2.0)
    assert rad.sol_fraction(0.5 * Dg, 1.3, 0.73, 51e3) == 1.0
    assert rad.sol_fraction(1.5 * Dg, 1.3, 0.73, 51e3) < 1.0
    assert rad.gel_dose(1.0, 4.0, 1e5) == np.inf


def test_fit_recovers_parameters():
    D = np.array([60e3, 100e3, 200e3, 400e3])
    s = rad.sol_fraction(D, 1.3, 0.73, 51e3)
    ratio, GM, Dg = rad.fit_charlesby_pinner(D, s)
    assert ratio == pytest.approx(0.73 / 1.3, rel=1e-6)
    assert GM == pytest.approx(1.3 * 51e3, rel=1e-6)
    assert Dg == pytest.approx(rad.gel_dose(1.3, 0.73, 51e3), rel=1e-6)


def test_simulation_matches_formula():
    rng = np.random.default_rng(1)
    Pn = 500
    lengths = rng.geometric(1 / Pn, size=20000)
    q, p = 2.5 / Pn, 1.5 / Pn            # сшивок и разрывов на звено
    s = rad.simulate_sol(lengths, q, p, rng)
    # G_s/(2G_x) = p/(2q); 1/(2qP_n)
    y = p / (2 * q) + 1 / (2 * q * Pn)
    assert s + np.sqrt(s) == pytest.approx(y, abs=0.03)


def test_oxidized_depth_against_ode():
    P, p, r = 1e-14, 2.1e4, 1e-4
    L = rad.oxidized_depth(P, p, r)
    # P·p'' = r, p(L) = p'(L) = 0
    sol = solve_ivp(lambda x, y: [y[1], r / P], (L, 0), [0, 0], rtol=1e-9)
    assert sol.y[0, -1] == pytest.approx(p, rel=1e-6)


def test_profile_first_order_limit():
    # β → 0: u'' = φu, u = ch(√φ(½ − x))/ch(√φ/2)
    x, u, r = rad.oxidation_profile(9.0, 1e-6)
    assert u == pytest.approx(np.cosh(3 * (0.5 - x)) / np.cosh(1.5), abs=1e-4)
    assert r == pytest.approx(u, abs=1e-4)


def test_profile_oxygen_balance():
    # поток через поверхность равен поглощению в половине пластины
    x, u, r = rad.oxidation_profile(22.7, 6.0, n=2001)
    assert -(u[1] - u[0]) / (x[1] - x[0]) == pytest.approx(22.7 * np.trapezoid(r, x), rel=0.01)


def test_two_networks_limits():
    old, new = rad.two_networks(0.0, 150.0, 2.8, 0.29, 930.0)
    assert (old, new) == (150.0, 0.0)
    old, new = rad.two_networks(1e6, 150.0, 2.8, 0.0, 930.0)
    assert old == 150.0 and new == pytest.approx(rad.network_chains(2.8, 1e6, 930.0))
