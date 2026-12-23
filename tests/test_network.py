import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rti import network as nw


def test_shares():
    m, d, p = nw.shares(100, 60, 20)
    assert (m, d, p) == pytest.approx((0.2, 0.4, 0.4))
    # концы: эффективная плотность меньше химической на одно и то же число
    assert nw.shares(100 - 10, 60 - 10, 20 - 10, ends=10) == pytest.approx((0.2, 0.4, 0.4))
    assert nw.bridge_length(8, 5) == 4 and nw.off_bridge(2.0, 5) == 8


def test_maturation():
    y0, k = (1.0, 2.0, 3.0), (0.004, 0.006, 0.003)
    f = lambda t, y: [k[2] * y[1], k[0] * y[2] - k[2] * y[1], -(k[0] + k[1]) * y[2]]
    sol = solve_ivp(f, (0, 120), y0, rtol=1e-10, atol=1e-12).y[:, -1]
    y = nw.mature(120, y0, *k)
    assert y == pytest.approx(tuple(sol), rel=1e-7)
    assert nw.fit_maturation(y0, y, 120) == pytest.approx(k, rel=1e-6)
    short, broken = nw.fluxes(y0, y)
    assert short / broken == pytest.approx(4 / 6)


def test_nmr():
    # наклоны Нарделли и др.: 21 Гц на 1e-5 моль/г дают 1,7
    assert nw.nmr_density(21) / 1e-5 == pytest.approx(1.7, abs=0.01)
    tau = 1e-5
    assert nw.dq_buildup(tau, 200) == pytest.approx(0.2 * (2 * np.pi * 200 * tau)**2, rel=1e-3)
    assert nw.dq_buildup(1, 200) == pytest.approx(0.5)
