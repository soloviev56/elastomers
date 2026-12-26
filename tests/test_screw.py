import numpy as np
import pytest

from rti import processing as pr
from rti import screw as sc

S = sc.Screw(0.15, 0.15, 0.015, 0.015, 0.75, 0.0003)


def test_newtonian_channel():
    t = np.tan(S.theta)
    for G in (0.0, 3.0, 6.0):
        q, e, s = sc.channel_flow(1.0, G, t)
        r = 1 - G / 6
        assert q == pytest.approx(0.5 * r, abs=1e-9)
        # Тадмор, ур. 12.1-10: диссипация, делённая на cos²θ
        assert e == pytest.approx((4 - 6 * np.cos(S.theta) ** 2 * r + 3 * np.cos(S.theta) ** 2 * r**2)
                                  / np.cos(S.theta) ** 2, rel=1e-8)


def test_power_law_plates():
    # без поперечного потока — решение rti.processing
    for n in (0.6, 0.3):
        for g in (0.1, 0.3):
            assert 2 * sc.channel_flow(n, 6 * g)[0] == pytest.approx(pr.plate_flow_power_law(n, g)[0], abs=2e-3)


def test_energy_balance():
    # работа корпуса = диссипация + G·q (насосная мощность)
    n, G, t = 0.4, 1.5, np.tan(S.theta)
    q, e, s = sc.channel_flow(n, G, 0.0)
    assert s == pytest.approx(e + G * q, rel=2e-3)


def test_newtonian_screw_and_max_pressure():
    mu, N = 1e4, 0.5
    assert sc.screw_flow(S, N, 1e6, mu, 1.0)[0] == pytest.approx(sc.newton_flow(S, N, 1e6, mu), rel=1e-6)
    p = sc.max_pressure(S, N, mu, 1.0)
    assert sc.newton_flow(S, N, p, mu) == pytest.approx(0, abs=1e-9)


def test_die_and_operating_point():
    die = (0.1, 0.006, 0.03)
    Q = 1.5e-4
    assert sc.slit_flow(sc.slit_pressure(Q, *die, 1e5, 0.25), *die, 1e5, 0.25) == pytest.approx(Q)
    # ньютоновский предел: Q = Wh³ΔP/(12μL)
    assert sc.slit_flow(1e6, *die, 1e4, 1.0) == pytest.approx(0.1 * 0.006**3 * 1e6 / (12 * 1e4 * 0.03))
    Q, P = sc.operating_point(S, 0.5, die, 1e5, 0.25)
    assert Q == pytest.approx(sc.screw_flow(S, 0.5, P, 1e5, 0.25)[0], rel=1e-4)


def test_heated_run_limits():
    die = (0.1, 0.006, 0.03)
    iso = sc.operating_point(S, 0.5, die, 1e5, 0.25)
    r = sc.heated_run(S, 0.5, die, 1e5, 0.25, 0.0, 100.0)
    assert r["Q"] == pytest.approx(iso[0], rel=2e-3) and r["P"] == pytest.approx(iso[1], rel=2e-3)
    c = sc.heated_run(S, 0.5, die, 1e5, 0.25, 0.012, 80.0, alpha=300.0, Tb=70.0)
    a = sc.heated_run(S, 0.5, die, 1e5, 0.25, 0.012, 80.0)
    assert 80 < c["T"] < a["T"]
