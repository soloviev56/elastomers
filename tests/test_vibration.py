import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rti import vibration as vb


def test_crossover_and_resonance():
    for eta in (0.05, 0.3):
        assert vb.transmissibility(np.sqrt(2), eta) == pytest.approx(1)
        assert vb.transmissibility(1, eta) == pytest.approx(np.sqrt(1 + 1 / eta**2))
    assert vb.transmissibility_viscous(np.sqrt(2), 0.2) == pytest.approx(1)


def test_ratio_for_inverts():
    r = vb.ratio_for(0.15, 0.1)
    assert r > np.sqrt(2) and vb.transmissibility(r, 0.1) == pytest.approx(0.15)


def test_modulus_form_matches_constant():
    assert vb.transmissibility_modulus(30, 10, 1 + 0.2j) == pytest.approx(vb.transmissibility(3, 0.2))


def test_deflection_roundtrip():
    assert vb.natural_frequency(vb.static_deflection(7.0, 1.4), 1.4) == pytest.approx(7)
    assert vb.natural_frequency(0.001) == pytest.approx(15.76, abs=0.01)


@pytest.mark.parametrize("tf", [0.1, 0.25, 0.5, 1.0])
def test_shock_against_ode(tf):
    w = 2 * np.pi
    base = lambda t: np.sin(np.pi * t / tf) if t < tf else 0.0
    # z — относительное смещение, абсолютное ускорение массы = −w² z
    s = solve_ivp(lambda t, y: [y[1], -base(t) - w * w * y[0]], (0, tf + 1.2), [0, 0], max_step=tf / 200, rtol=1e-8)
    assert vb.shock_ratio(tf) == pytest.approx(np.abs(w * w * s.y[0]).max(), rel=2e-3)


def test_cylinder():
    k, G, h = 3e5, 0.7e6, 0.03
    d = vb.cylinder_mount(k, G, h)
    assert vb.compression_modulus(G, d / 4 / h) * np.pi * d**2 / 4 / h == pytest.approx(k)
