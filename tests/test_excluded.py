import numpy as np
import pytest

from rti import excluded as ev


def test_short_walks_match_exact_enumeration():
    """N = 4: точный перебор блужданий без самопересечений на кубической решётке."""
    steps = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
    walks = [[(0, 0, 0)]]
    for _ in range(4):
        walks = [w + [q] for w in walks for s in steps if (q := tuple(np.add(w[-1], s))) not in w]
    assert len(walks) == 726                                    # известное число блужданий
    exact = np.mean([np.dot(w[-1], w[-1]) for w in walks])
    sim = ev.pivot_walks(4, 6000, np.random.default_rng(1), thin=5)[:, 0].mean()
    assert sim == pytest.approx(exact, rel=0.03)


def test_ideal_walk():
    r2, rg2 = ev.pivot_walks(100, 3000, np.random.default_rng(2), avoid=False).mean(axis=0)
    assert r2 == pytest.approx(100, rel=0.06)
    assert r2 / rg2 == pytest.approx(6, rel=0.06)


def test_flory_alpha_limits():
    assert ev.flory_alpha(0) == pytest.approx(1)
    z = 1e-4
    assert ev.flory_alpha(z)**2 == pytest.approx(1 + 4 / 3 * z, abs=1e-6)
    assert ev.flory_alpha(1e10) == pytest.approx((4 / 3 * 1e10)**0.2, rel=1e-3)
    with pytest.raises(ValueError):
        ev.flory_alpha(-1)


def test_semidilute_is_independent_of_chain_length():
    """ξ и π не зависят от N, а R² ∝ N, если R0 ∝ N^ν, c* ∝ N^(1−3ν)."""
    nu, c = 0.588, 50.0
    xi, R = zip(*[ev.semidilute(c / N**(1 - 3 * nu), N**nu, nu) for N in (1e3, 1e4)])
    assert xi[0] == pytest.approx(xi[1])
    assert R[1]**2 / R[0]**2 == pytest.approx(10)
    m = ev.semidilute_exponents(nu)["pi"]
    pi = [c / N * (c / N**(1 - 3 * nu))**(m - 1) for N in (1e3, 1e4)]
    assert pi[0] == pytest.approx(pi[1])


def test_overlap_and_penetration():
    assert ev.overlap_concentration(3.26e5, 31.6) == pytest.approx(4.10e-3, rel=0.01)
    # твёрдые шары радиуса a: B2 = 4 V, R_g² = 3a²/5
    a, M = 10.0, 1e5
    V = 4 / 3 * np.pi * (a * 1e-7)**3
    A2 = 4 * V * 6.02214076e23 / M**2
    assert ev.penetration(M, a * np.sqrt(0.6), A2) == pytest.approx(1.62, abs=0.01)
    assert ev.flory_exponent(3) == pytest.approx(0.6) and ev.flory_exponent(5) == 0.5
