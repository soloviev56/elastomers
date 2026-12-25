import numpy as np
import pytest
from scipy.integrate import solve_bvp, solve_ivp

from rti import dma


def test_frame_roundtrip_and_limits():
    k = 1e5 * (1 + 0.3j)
    m = dma.with_frame(k, 1e6)
    assert dma.without_frame(m, 1e6) == pytest.approx(k)
    assert abs(m) < abs(k) and m.imag / m.real < 0.3
    # tg δ_изм = tg δ/(1 + |k|²/(k′K))
    assert m.imag / m.real == pytest.approx(0.3 / (1 + abs(k) ** 2 / (k.real * 1e6)))
    assert dma.with_frame(1e12, 1e6).real == pytest.approx(1e6, rel=1e-5)


def test_inertia_against_wave_equation():
    G, rho, h, f = 0.5e6, 1100.0, 5e-3, 300.0
    k2 = (2 * np.pi * f) ** 2 * rho / G
    x = np.linspace(0, h, 50)
    sol = solve_bvp(lambda x, y: [y[1], -k2 * y[0]], lambda a, b: [a[0], b[0] - 1], x, [x / h, np.ones_like(x) / h])
    assert dma.inertia_ratio(G, rho, h, f).real == pytest.approx(sol.sol(h)[1] * h, rel=1e-4)
    f1 = dma.inertia_limit(G, rho, h, 0.01)
    assert dma.inertia_ratio(G, rho, h, f1).real == pytest.approx(0.99, abs=2e-4)


def test_beam_schemes():
    # два зажатых конца — это две консоли с зажатым концом половинной длины
    assert dma.b_bending(1, 0.1, 2, "dual") == pytest.approx(2 * dma.b_bending(1, 0.1, 1, "guided"))
    assert dma.b_bending(1, 0.1, 2, "three-point") == pytest.approx(2 * dma.b_bending(1, 0.1, 1, "cantilever"))
    assert dma.shear_deflection(0.1, 2, "dual") == pytest.approx(dma.shear_deflection(0.1, 1, "guided"))


def test_resonance_and_decrement():
    t = 0.2
    r = np.linspace(0.5, 1.5, 200001)
    x = 1 / np.abs(1 - r**2 + 1j * t)
    for level in (1 / np.sqrt(2), 0.5):
        inside = r[x >= level * x.max()]
        assert dma.resonance_edges(t, level) == pytest.approx((inside[0], inside[-1]), abs=2e-5)
        assert dma.tan_from_width(inside[0], inside[-1], 1.0, level) == pytest.approx(t, rel=0.03)
    # свободные колебания с вязким демпфером
    c = 0.4
    peak = lambda s, y: y[1]
    peak.direction = -1
    sol = solve_ivp(lambda s, y: [y[1], -y[0] - c * y[1]], (0, 30), [1, 0], events=peak, rtol=1e-10, atol=1e-13)
    s, a = sol.t_events[0], sol.y_events[0][:, 0]
    s, a = s[s > 1], a[-len(s[s > 1]):]
    delta, w = np.log(a[0] / a[1]), 2 * np.pi / (s[1] - s[0])
    assert dma.tan_from_decrement(delta) == pytest.approx(w * c, rel=1e-5)


def test_samples():
    assert dma.samples_to_resolve(2, 0.2) == 7
    assert dma.samples_to_resolve(1.2, 0.2) > dma.samples_to_resolve(1.5, 0.2)
