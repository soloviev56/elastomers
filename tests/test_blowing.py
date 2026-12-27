import numpy as np
import pytest

from rti import blowing as bl


def test_yields_match_tables():
    assert bl.gas_yield(358.4, 2) == pytest.approx(125, abs=0.2)     # ОБСГ
    assert bl.gas_yield(84.01, 0.5) == pytest.approx(133.4, abs=0.1)  # сода


def test_shell_closed_form():
    # из нулевой поры: 2/λ + 1/(2λ⁴), λ — вытяжка наружной поверхности; предел 5/2
    for x in (0.05, 0.5, 3.0):
        L = (1 + x) ** (1 / 3)
        assert bl.shell(x) == pytest.approx(2 / L + 0.5 / L**4, rel=2e-2)
    assert bl.shell(1.0, 1.0) == pytest.approx(0, abs=1e-12)


def test_gas_balance():
    g, x, T, S = 5.0, 0.4, 150.0, 0.06
    P = bl.mould_pressure(g, x, T, S)
    assert P * x * 273.15 / (T + 273.15) + S * P == pytest.approx(g)
    assert bl.free_ratio(5.0, 0.0) == pytest.approx(5.0)


def test_expand_limits():
    assert bl.expand(5, 1.0, 25, 0.06) == pytest.approx(bl.free_ratio(5, 25, 0.06), rel=1e-3)
    assert bl.expand(5, 5e5) < bl.expand(5, 2e5) < bl.free_ratio(5)
    assert bl.expand(0.3, 1e6, S=0.1) == 0.0     # давление ниже 5G/2


def test_kissinger_recovers_input():
    E, A = 150e3, 1e16
    b = np.array([2.5, 5, 10, 20.0]); Tp = []
    from scipy.optimize import brentq
    for v in b:
        Tp.append(brentq(lambda T: E * v / 60 / (bl.R * (T + 273.15)**2) - bl.rate(E, A, T), 60, 300))
    E1, A1 = bl.kissinger(b, Tp)
    assert E1 == pytest.approx(E, rel=1e-6) and A1 == pytest.approx(A, rel=1e-4)


def test_foam_limits():
    # сетка появляется после всего газа — свободное расширение
    r = bl.foam(4, 0.05, 1000, 2000, 5e5, 150)
    assert r["x"][-1] == pytest.approx(bl.free_ratio(4, 150), rel=1e-2)
    # сетка готова раньше газа — равновесие сшитой резины
    r = bl.foam(4, 1e-3, -10, -9, 3e5, 150)
    assert r["x"][-1] == pytest.approx(bl.expand(4 * r["gas"][-1], 3e5, 150), rel=0.03)


def test_foam_grid():
    a = bl.foam(5, 0.004, 120, 500, 5e5, 150, n=100)["x"][-1]
    b = bl.foam(5, 0.004, 120, 500, 5e5, 150, n=250)["x"][-1]
    assert a == pytest.approx(b, rel=0.02)
