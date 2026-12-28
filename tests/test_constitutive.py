import numpy as np
import pytest

from rti import constitutive as c, swell

G = np.array([13.24, 23.37, 84.14]) * 1e3
LAM = np.array([23.16, 2.67, 0.31])


def test_objectivity():
    """Вращение напряжённого тела: обычная производная не нуль, объективные — нуль."""
    s, L = np.diag([3.0, 1.0, 0.0]), np.array([[0, -2.0, 0], [2.0, 0, 0], [0, 0, 0]])
    ds = L @ s + s @ L.T
    assert np.abs(ds).max() > 1
    for a in (1, 0.4, 0, -1):
        assert c.objective_rate(ds, s, L, a) == pytest.approx(np.zeros((3, 3)))


def test_maxwell_shear():
    t = np.linspace(0, 40, 50)
    s = c.startup(c.shear_L(3.0), 2.0, 1.5, t)
    assert s[:, 0, 1] == pytest.approx(9.0 * (1 - np.exp(-t / 1.5)), abs=1e-5)
    assert s[-1, 0, 0] - s[-1, 1, 1] == pytest.approx(2 * 2 * 4.5**2, rel=1e-5)
    assert s[-1, 1, 1] - s[-1, 2, 2] == pytest.approx(0, abs=1e-6)


def test_lodge_equals_maxwell():
    t = np.array([0.1, 1.0, 5.0])
    tau, n1 = c.kbkz_startup("shear", 2.0, G, LAM, t)
    s = c.startup(c.shear_L(2.0), G, LAM, np.r_[0, t])[1:]
    assert tau == pytest.approx(s[:, 0, 1], rel=1e-4) and n1 == pytest.approx(s[:, 0, 0] - s[:, 1, 1], rel=1e-4)
    e = c.kbkz_startup("extension", 0.5, G, LAM, t)
    s = c.startup(c.extension_L(0.5), G, LAM, np.r_[0, t])[1:]
    assert e == pytest.approx(s[:, 0, 0] - s[:, 1, 1], rel=1e-4)


def test_extension():
    assert c.maxwell_extension(1e-6, G, LAM) == pytest.approx(3 * (G * LAM).sum(), rel=1e-3)
    assert np.isinf(c.maxwell_extension(0.5, 1.0, 1.0))
    y = c.startup(c.extension_L(0.2), 1.0, 1.0, [0, 60])[-1]
    assert (y[0, 0] - y[1, 1]) / 0.2 == pytest.approx(c.maxwell_extension(0.2, 1.0, 1.0), rel=1e-4)


def test_wagner_steady():
    rate = np.array([0.1, 3.0, 100.0])
    a, b = c.kbkz_steady_shear(rate, G, LAM, c.damping_exp(0.18)), swell.wagner(rate, G, LAM, 0.18)
    assert a[0] == pytest.approx(b[0], rel=1e-3) and a[1] == pytest.approx(b[1], rel=1e-3)


def test_giesekus():
    s = c.startup(c.shear_L(0.01), 1.0, 1.0, [0, 30], alpha=0.3)[-1]
    assert (s[1, 1] - s[2, 2]) / (s[0, 0] - s[1, 1]) == pytest.approx(-0.15, rel=0.01)
    e = c.startup(c.extension_L(50.0), 1.0, 1.0, [0, 5], alpha=0.3)[-1]
    assert (e[0, 0] - e[1, 1]) / 50 == pytest.approx(2 / 0.3, rel=0.02)
