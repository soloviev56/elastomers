import numpy as np
import pytest

from rti import tack as tk


def test_penetration_matches_simulation():
    t = np.array([1.0, 16.0])
    sim = tk.simulate_penetration(t, 1.0, 0.1, 20000, np.random.default_rng(1), substeps=400)
    assert sim == pytest.approx(tk.penetration(t, 1.0, 0.1), rel=0.05)
    assert tk.penetration(16, 1, 1) == pytest.approx(2 * tk.penetration(1, 1, 1))


def test_contact():
    G, slope = 1e6, 0.05
    assert tk.full_contact_pressure(3 * G, slope) == pytest.approx(4 * np.pi * G * slope)
    # вязкое тело: за время t сдвиговая жёсткость падает до η/t
    P = 2e5
    t = tk.contact_time(1e7, P, slope)
    assert tk.full_contact_pressure(3 * 1e7 / t, slope) == pytest.approx(P)


def test_healing_and_exponent():
    t = np.array([1.0, 3, 10])
    assert tk.time_exponent(t, tk.healing(t, 100)) == pytest.approx(0.25)
    assert tk.healing(200, 100) == 1
    assert tk.reptation_time(np.pi**2 / 12, 1.0) == pytest.approx(1)
    assert tk.arrhenius_factor(4e4, 300, 340) > 1
