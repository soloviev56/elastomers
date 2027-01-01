"""Кинетика ингибированного окисления."""

import numpy as np
import pytest

from rti import inhibition as ih

BR = ih.System(A=0.5, w0=1e-6)
PE = ih.System(A=1.7 * 60 / 4e4, f=2.0, w0=0.0, k_d=6.6e-7, sigma=2.0, P_inf=3.0)   # Ришо, 110 °C


def test_uninhibited_steady_state():
    r = ih.oxidize(ih.with_(BR, w0=0.0), 0.0, 20 / BR.k_d, P0=1.0)
    assert r.y[0, -1] == pytest.approx(BR.P_inf, rel=1e-3)


def test_critical_is_zero_growth():
    for k_s in (0.0, 1e-3):
        q = ih.with_(BR, k_s=k_s)
        assert ih.growth(q, ih.critical(q)) == pytest.approx(0, abs=1e-15)
    assert ih.critical(ih.with_(BR, f=0.5)) == np.inf


def test_quasistationary_induction_period():
    q = ih.with_(BR, w0=1e-8)
    c0 = 6 * ih.critical(q)
    assert ih.delay(q, c0) == pytest.approx(float(ih.tau_branched(q, c0)), rel=0.02)


def test_no_branching_linear_and_oxygen():
    q = ih.with_(BR, sigma=1e-9, P_inf=1e4)
    tau = float(ih.tau_linear(q, 1.0))
    r = ih.oxidize(q, 1.0, 0.9 * tau, t_eval=[0.5 * tau, 0.9 * tau])
    assert r.y[1] == pytest.approx([0.5, 0.1], rel=1e-2)
    assert r.y[2] == pytest.approx(ih.oxygen_inhibited(q.A, [0.5 * tau, 0.9 * tau], tau), rel=2e-2)


def test_first_order_loss():
    k = 1e-6
    q = ih.with_(BR, sigma=1e-9, P_inf=1e4, k_v=k)
    tau = float(ih.tau_loss(q, 2.0, k))
    c = ih.oxidize(q, 2.0, 1.2 * tau, t_eval=[0.98 * tau, 1.1 * tau]).y[1]
    assert 0 < c[0] < 0.1 and c[1] < 0.02


def test_polyethylene_table():
    """Расчёт Ришо (2013, табл. 3), 110 °C: связь P и c — без подгонки."""
    rows = np.array([[1.3e-2, 1.4e-3, 7.9e-3], [1.3e-2, 2.3e-3, 5.5e-3], [1.3e-2, 4.6e-3, 2.1e-3],
                     [6.5e-3, 8.9e-4, 4.8e-3], [6.5e-3, 2.4e-3, 2.6e-3], [6.5e-3, 9.0e-3, 2.3e-4]])
    c0, P, c = rows.T
    assert 1e-4 + PE.A * np.log(c0 / c) == pytest.approx(P, rel=0.06)
    t = 4580 * 3600.0
    r = ih.oxidize(PE, 1.3e-2, t, P0=1e-4)
    assert r.y[1, -1] == pytest.approx(7.9e-3, rel=0.12)
    assert r.y[0, -1] == pytest.approx(1e-4 + PE.A * np.log(1.3e-2 / r.y[1, -1]), rel=0.02)
    assert ih.tau_autoinitiated(PE, 2.6e-2, 1e-4) == pytest.approx(2 * ih.tau_autoinitiated(PE, 1.3e-2, 1e-4))
