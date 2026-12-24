import numpy as np
import pytest

from rti import selfheat as sh


@pytest.mark.parametrize("shape", ["plate", "cylinder", "sphere"])
def test_steady_matches_formula(shape):
    q, R, k, h = 2e5, 0.02, 0.28, 15.0
    r, T = sh.steady(lambda T: np.full_like(T, q), R, k, h, shape, 20.0)
    c, s = sh.steady_rise(q, R, k, h, shape)
    n = sh.SHAPES[shape]
    assert np.allclose(T - 20, s + q * (R**2 - r**2) / (2 * n * k), rtol=2e-3)
    assert T[0] - 20 == pytest.approx(c, rel=2e-3)


def test_frank_kamenetskii_limits():
    for shape, value in (("plate", 0.878), ("cylinder", 2.0), ("sphere", 3.322)):
        assert sh.critical_delta(shape) == pytest.approx(value, rel=0.01)


def test_transient_reaches_steady_state():
    q = lambda T: 1e5 * np.exp(-0.01 * (T - 20))
    t = np.linspace(0, 6000, 1201)
    out = sh.transient(q, 0.01, 0.28, 2e6, t, 20.0, "plate")
    r, T = sh.steady(q, 0.01, 0.28, 20.0, "plate")
    assert out[-1, 0] == pytest.approx(T[0], abs=0.1)
    assert (out[1, 0] - 20) / t[1] == pytest.approx(1e5 / 2e6, rel=0.02)     # адиабатический старт


def test_short_cylinder_limits():
    q, R, k = 2e5, 0.01, 0.28
    _, _, T = sh.short_cylinder(q, R, 0.2, k, 1e9, 1e9)
    assert T[30, 0] == pytest.approx(q * R**2 / (4 * k), rel=0.01)           # длинный цилиндр
    _, _, T = sh.short_cylinder(q, 0.2, 0.01, k, 1e9, 1e9)
    assert T[:, 0].max() == pytest.approx(q * 0.01**2 / (8 * k), rel=0.01)   # пластина
    r, z, T = sh.short_cylinder(q, R, 0.02, k, 15.0, 100.0)                  # баланс тепла
    a = (np.linspace(0, R, 41)[1:]**2 - np.linspace(0, R, 41)[:-1]**2) / 2
    dz, dr = 0.02 / 60, R / 40
    out = (T[:, -1] * R * dz / (dr / 2 / k + 1 / 15)).sum() + ((T[0] + T[-1]) * a / (dz / 2 / k + 1 / 100)).sum()
    assert out == pytest.approx(q * R**2 / 2 * 0.02, rel=1e-6)


def test_ulmer_reference_point():
    """He et al. (2022): G″ ≈ 0,25 МПа при γ₀ = 20 %."""
    assert sh.ulmer_loss(0.2, 0.05729, 0.3054, 0.3166, 0.03029, 0.5573) == pytest.approx(0.2506, abs=0.006)
