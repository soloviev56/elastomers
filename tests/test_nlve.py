import numpy as np
import pytest

from rti import nlve


def test_eight_chain_small_strain_modulus():
    e = 1e-5
    assert nlve.eight_chain_true(1 + e, 0.8, 6.0) / (3 * e) == pytest.approx(0.8, rel=1e-3)


def test_separable_step_and_linear_limit():
    g, tau = np.array([0.3, 0.2]), np.array([1.0, 50.0])
    t = np.r_[0, np.geomspace(0.01, 500, 200)]
    s, q = nlve.separable(t, np.full(len(t), 2.0), g, tau)
    assert np.allclose(s, 2 * (0.5 + np.exp(-t[:, None] / tau) @ g))
    # гармоника: потери за цикл = π·ε²·Σ g ωτ/(1 + ω²τ²)
    w = 0.3; t = np.linspace(0, 200 * np.pi / w, 200001); e = np.sin(w * t)
    s, _ = nlve.separable(t, e, [0.3], [1.0])
    last = t >= t[-1] - 2 * np.pi / w - 1e-9
    assert np.trapezoid(s[last], e[last]) == pytest.approx(np.pi * 0.3 * w / (1 + w**2), rel=2e-3)


def test_log_prony_slope():
    g, tau = nlve.prony_log(0.03, 1e-5, 1e7)
    G = lambda t: 1 - g.sum() + (g * np.exp(-t / tau)).sum()
    assert G(1.0) - G(100.0) == pytest.approx(0.06, rel=0.02)


def test_two_network_limits():
    """Очень быстро — работают обе сетки, очень медленно — только A."""
    net = nlve.TwoNetwork(0.8, 6.0, 0.8, 3e4, 7)
    t = np.linspace(0, 1, 101); lam = 1 - 0.3 * t
    A = nlve.eight_chain_true(lam, 0.8, 6.0) / lam
    fast, v = net.run(t * 1e-30, lam)
    assert np.allclose(fast, 1.8 * A, rtol=1e-3)
    slow, _ = net.run(t * 1e30, lam)
    assert np.allclose(slow[1:], A[1:], rtol=0.02)


def test_hysteresis_of_elastic_body_is_zero():
    t, lam = nlve.triangle(-0.4, 0.1, 1)
    assert nlve.hysteresis(lam, lam - 1) == pytest.approx(0, abs=1e-12)
