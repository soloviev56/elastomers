import numpy as np
import pytest

from rti import quality as q


@pytest.mark.parametrize("n, d2, d3, A2, D4", [
    (2, 1.128, 0.853, 1.880, 3.267),
    (4, 2.059, 0.880, 0.729, 2.282),
    (5, 2.326, 0.864, 0.577, 2.114),
])
def test_shewhart_constants_match_tables(n, d2, d3, A2, D4):
    # табличные константы карт X̄–R (ИСО 7870-2, Монтгомери)
    c = q.xbar_r_constants(n)
    assert c["d2"] == pytest.approx(d2, abs=1e-3)
    assert c["d3"] == pytest.approx(d3, abs=1e-3)
    assert c["A2"] == pytest.approx(A2, abs=1e-3)
    assert c["D4"] == pytest.approx(D4, abs=1e-3)
    assert c["D3"] == 0.0


def test_d2_monte_carlo():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200_000, 4))
    assert np.ptp(x, axis=1).mean() == pytest.approx(q.d2(4), rel=5e-3)


def test_limits_recover_sigma():
    rng = np.random.default_rng(2)
    x = 50 + 2.0 * rng.standard_normal((2000, 4))
    lim = q.xbar_r_limits(x)
    assert lim["sigma"] == pytest.approx(2.0, rel=0.02)
    assert lim["UCL"] - lim["center"] == pytest.approx(3 * 2.0 / 2, rel=0.03)


def test_capability_and_arl():
    cp, cpk, out = q.capability(0.0, 1.0, -3.0, 3.0)
    assert (cp, cpk) == (1.0, 1.0) and out == pytest.approx(0.0027, abs=1e-4)
    assert q.arl_xbar(0.0, 4) == pytest.approx(370.4, abs=0.1)
    assert q.repeatability_factor() == pytest.approx(2.77, abs=0.005)
    assert q.oc_curve(0.0, 50, 1) == 1.0
