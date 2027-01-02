import numpy as np
import pytest

from rti import nano


def test_surface_is_area_over_mass():
    w, t, rho = 1e-5, 1e-9, 2600
    assert nano.specific_surface("plate", t, rho) == pytest.approx(2 * w**2 / (rho * w**2 * t))
    d = 30e-9
    assert nano.specific_surface("sphere", d, 1800) == pytest.approx(np.pi * d**2 / (1800 * np.pi * d**3 / 6))


def test_bragg():
    assert nano.bragg(10.2) == pytest.approx(0.866, abs=0.001)


def test_halpin_tsai_limits():
    assert nano.halpin_tsai(0.1, 1, 5) == pytest.approx(1)
    assert nano.halpin_tsai(0.1, 1e9, 5) == pytest.approx((1 + 0.5) / 0.9)
    big = nano.halpin_tsai(0.1, 10, 1e9)                      # правило смесей при длинных частицах
    assert big == pytest.approx(0.1 * 10 + 0.9, rel=1e-6)


def test_barrier_roundtrip_and_orientation():
    assert nano.aspect_from_barrier(0.02, nano.barrier(0.02, 150)) == pytest.approx(150)
    assert nano.barrier(0.02, 150, 1) < nano.barrier(0.02, 150, 0) < nano.barrier(0.02, 150, -0.5)
    assert nano.barrier(0.02, 150, -0.5) == pytest.approx(0.98)


def test_segment_distance_brute_force():
    rng = np.random.default_rng(1)
    s = np.linspace(-0.5, 0.5, 201)
    for _ in range(20):
        p, q = rng.normal(size=(2, 3)) * 0.6
        u, v = rng.normal(size=(2, 3))
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        a, b = p + s[:, None] * u, q + s[:, None] * v
        brute = np.linalg.norm(a[:, None] - b[None], axis=-1).min()
        assert nano.segment_distance(p, u, q[None], v[None])[0] == pytest.approx(brute, abs=6e-3)


def test_rods_percolate_near_excluded_volume_rule():
    B = np.mean([nano.simulate_rods(15, 3, s) for s in range(3)])
    assert 1.1 < B < 1.9
