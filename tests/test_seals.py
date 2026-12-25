import numpy as np
import pytest

from rti import seals as se


def test_squeeze_with_tolerances():
    assert se.squeeze(5.0, 4.0) == pytest.approx(0.2)
    lo, hi = se.squeeze_range(3.53, 0.10, 2.8, 0.05)
    assert lo == pytest.approx(1 - 2.85 / 3.43) and hi == pytest.approx(1 - 2.8 / 3.63)
    lo2, _ = se.squeeze_range(3.53, 0.10, 2.8, 0.05, stretch=0.04)
    assert lo2 < lo


def test_groove_fill():
    assert se.groove_fill(4.0, np.pi, 4.0) == pytest.approx(1.0)
    assert se.groove_fill(4.0, np.pi, 5.0, 0.25) == pytest.approx(1.0)


def test_hertz_consistency():
    """Полуэллипс шириной b с пиком p0 даёт ту же силу."""
    f = se.lindley(0.2)
    assert np.pi / 4 * se.contact_width(f) * se.peak_pressure(f) == pytest.approx(f)


def test_slot_leak_cubic():
    q = se.slot_leak(1e-6, 0.3, 2e-3, 1e7, 1e-3)
    assert q == pytest.approx(0.3 * 1e-18 * 1e7 / (12 * 1e-3 * 2e-3))
    assert se.slot_leak(2e-6, 0.3, 2e-3, 1e7, 1e-3) == pytest.approx(8 * q)


def test_ring_fem():
    """Без окружной силы — формула Линдли, с удержанием — жёстче примерно в 4/3."""
    free = se.compress_ring(0.20, n=8, steps=8, hoop_free=True)[-1]
    held = se.compress_ring(0.20, n=8, steps=8)[-1]
    assert free["force"] == pytest.approx(se.lindley(0.2), rel=0.06)
    assert 1.25 < held["force"] / free["force"] < 1.4
    assert held["peak"] == pytest.approx(se.peak_pressure(held["force"]), rel=0.08)
    assert free["hoop"] > 1.05
