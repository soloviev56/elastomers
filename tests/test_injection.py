import numpy as np
import pytest
from scipy.integrate import solve_ivp
from rti import injection as inj
from rti import thermo


def test_adiabatic_pressure_matches_ode():
    c = inj.Compound()
    Q, R, L, T0 = 2e-5, 3e-3, 0.3, 100.0
    p_iso = inj.round_pressure(Q, R, L, c.K(T0), c.n)
    f = lambda x, y: [inj.round_pressure(Q, R, 1.0, c.K(y[0]), c.n) / c.rc]
    T = solve_ivp(f, (0, L), [T0], rtol=1e-10).y[0, -1]
    assert inj.adiabatic_pressure(p_iso, c.rc, c.b) == pytest.approx((T - T0) * c.rc, rel=1e-6)


def test_isothermal_slit_pressure():
    c = inj.Compound(b=0.0, k=1e-9)
    r = inj.fill_slit(c, 100, 100, 0.1, 2e-3, 5.0, ny=60, nx=20)
    V, h = 0.1 / 5, 1e-3
    exact = c.K0 * 0.1 / h * ((2 + 1 / c.n) * V / h) ** c.n
    assert r["P"] == pytest.approx(exact, rel=0.02)


def test_energy_balance_adiabatic():
    # без отвода тепла и при b = 0 работа давления равна приросту тепла
    c = inj.Compound(b=0.0, k=1e-9)
    r = inj.fill_slit(c, 100, 100, 0.1, 2e-3, 5.0, nx=100, ny=60)
    work = r["Pt"].mean()                       # ∫P dV / V
    assert (r["T"].mean() - 100) * c.rc == pytest.approx(work, rel=0.06)


def test_cure_heating_matches_series():
    c = inj.Compound()
    H = 0.01
    t, T, X = inj.cure_after(c, np.full(40, 100.0), H, 170, 200, dt=0.25)
    th = thermo.plate_heating_time(H, c.a, 5 / 70)
    assert np.interp(165, T[:, 0], t) == pytest.approx(th, rel=0.01)


def test_scorch_budget():
    c = inj.Compound(k=1e-9, K0=1.0)
    r = inj.fill_slit(c, 170, 170, 0.1, 2e-3, 10.0)
    assert r["D"].max() == pytest.approx(10 / 64.8, rel=0.03)
