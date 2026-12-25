import numpy as np
import pytest

from rti import tire


def test_cycle_loss_modes():
    """Прямое интегрирование σdε по циклу; показатели при равном tg δ."""
    E, td, e0 = 5e6, 0.2, 0.05
    d = np.arctan(td)
    t = np.linspace(0, 2 * np.pi, 20001)
    W = np.trapezoid(E * e0 * np.sin(t + d) * e0 * np.cos(t), t)
    assert tire.cycle_loss(E, td, "strain", e0) == pytest.approx(W, rel=1e-6)
    assert tire.cycle_loss(E, td, "stress", E * e0) == pytest.approx(W, rel=1e-6)
    assert tire.cycle_loss(E, td, "energy", E * e0**2) == pytest.approx(W, rel=1e-6)
    for mode, n in tire.MODE_EXPONENT.items():
        r = tire.cycle_loss(2 * E, td, mode, 1.0) / tire.cycle_loss(E, td, mode, 1.0)
        assert r == pytest.approx(2.0 ** (1 - n))
    with pytest.raises(ValueError):
        tire.cycle_loss(E, td, "x", 1)


def test_rolling():
    assert tire.rolling_change({"протектор": 0.3}, {"протектор": 0.5}) == pytest.approx(0.85)
    assert tire.rolling_work(1000, 0.01, 1e5) == pytest.approx(9.80665e6)
    assert tire.rolling_fuel(1000, 0.01, 1e5, 0.25, 32e6) == pytest.approx(9.80665e6 / 8e6)
