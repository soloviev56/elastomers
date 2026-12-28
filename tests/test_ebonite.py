import numpy as np
import pytest
from scipy.integrate import solve_bvp
from rti import ebonite as eb


def test_sulfur():
    assert eb.full_sulfur() == pytest.approx(47.06, abs=0.05)
    s = eb.full_sulfur()
    assert s / (100 + s) == pytest.approx(0.32, abs=0.001)          # C5H8S
    assert eb.full_sulfur("бутадиен", 0.5) == pytest.approx(29.6, abs=0.05)


def test_shrinkage_dilution():
    assert eb.shrinkage(47, inert=0.5) == pytest.approx(eb.shrinkage(47) / 2)
    assert 0.03 < eb.shrinkage(47) < 0.06


def test_critical_thickness():
    """Чуть ниже предела решение уравнения теплового взрыва есть, и разогрев около 1,2 RT²/E."""
    q, T, E, k = 1e5, 143.0, 134e3, 0.163
    beta = E / (8.314 * (T + 273.15) ** 2)
    l = 0.99 * eb.critical_thickness(q, T, E, k) / 2
    d = beta * q * l**2 / k
    x = np.linspace(0, 1, 50)
    s = solve_bvp(lambda x, y: [y[1], -d * np.exp(y[0])], lambda a, b: [a[1], b[0]], x, np.zeros((2, 50)))
    assert s.success and 0.9 < s.y[0, 0] < 1.2
    assert eb.critical_thickness(q, T, E, k, one_sided=True) == pytest.approx(l / 0.99)


def test_lag_matches_numeric():
    """Прямое решение равновесия плиты на мягком слое совпадает с формулой."""
    E, mu, h, G, H, L, a, dT = 3e9, 0.2, 4e-3, 1e6, 1.5e-3, 0.1, 5.8e-5, 60
    lam = eb.lag_length(E, mu, h, G, H)
    M = E / (1 - mu)
    # u — смещение плиты (сжатие к середине): M h u'' = G u / H; на краю M(u' + aΔT) = 0
    x = np.linspace(0, L, 100)
    s = solve_bvp(lambda x, y: [y[1], G * y[0] / (H * M * h)],
                  lambda p, q: [p[0], q[1] + a * dT], x, np.zeros((2, 100)))
    assert M * (s.sol(0.0)[1] + a * dT) == pytest.approx(eb.mismatch_stress(0, L, lam, E, mu, a, dT), rel=1e-3)
    assert -s.sol(L)[0] / H == pytest.approx(eb.edge_shear(L, lam, a, dT, H), rel=1e-3)


def test_wall_temperature():
    cold = eb.wall_temperature(100, 20, 1000, 6e-3, 0.163, 10)
    warm = eb.wall_temperature(100, 20, 1000, 6e-3, 0.163, 10, insulation=0.05)
    assert 20 < cold < warm < 100
    # поток внутрь равен потоку наружу
    assert (100 - cold) / (1 / 1000 + 6e-3 / 0.163) == pytest.approx((cold - 20) * 10)


def test_through_defects_monte_carlo():
    rng = np.random.default_rng(1)
    n, reach, hits = 40, 0.02, 0
    for _ in range(400):
        a, b = rng.random((n, 2)), rng.random((n, 2))
        d = np.abs(a[:, None] - b[None])
        d = np.minimum(d, 1 - d)
        hits += (np.hypot(d[..., 0], d[..., 1]) < reach).sum()
    assert hits / 400 == pytest.approx(eb.through_defects(n, n, 1.0, reach), rel=0.1)


def test_air_breakdown():
    assert eb.air_breakdown(0.01) == pytest.approx(30.3e3, rel=0.01)   # около 30 кВ на 1 см
