import numpy as np
import pytest

from rti import tube


def test_rouse_sums():
    x = np.linspace(0, 12, 400001)
    g = tube.rouse_modulus(x[1:], 400)
    assert np.trapezoid(g, x[1:]) == pytest.approx(np.pi**2 / 12, rel=0.01)
    g1, g2 = tube.rouse_moduli(1e-3)
    assert g2 / 1e-3 == pytest.approx(np.pi**2 / 12, rel=1e-3)
    assert g1 / g2**2 == pytest.approx(0.4, rel=1e-3)                  # J_e = 0,4 M/ρRT
    a, b = tube.rouse_moduli(1e3)
    assert a == pytest.approx(b, rel=0.05)                              # G′ = G″ ~ ω^½


def test_rouse_viscosity_consistent_with_time():
    M, z, a, M0, T, rho = 5e3, 1e-11, 6e-10, 54, 379, 850
    tr = tube.rouse_time(M, z, a, M0, T)
    eta = rho * 8.314462618 * T / (M * 1e-3) * np.pi**2 / 12 * tr
    assert tube.rouse_viscosity(M, z, a, M0, rho) == pytest.approx(eta, rel=1e-6)


def test_pure_reptation_simulation():
    t, mu = tube.tube_survival(6, 4000, np.random.default_rng(1), 0.5, moving=False)
    assert np.allclose(mu[::200], tube.reptation_mu(t[::200] / tube.reptation_time(6)), atol=0.03)
    assert tube.reptation_mu(0) == pytest.approx(1, abs=2e-3)
    assert tube.viscosity_factor(t, mu, 6) == pytest.approx(1, abs=0.05)


def test_result_does_not_depend_on_time_step():
    f = [tube.viscosity_factor(*tube.tube_survival(4, 3000, np.random.default_rng(2), dt), 4)
         for dt in (0.25, 1, 4)]
    assert max(f) / min(f) < 1.08


@pytest.mark.parametrize("Z", [8, 30])
def test_terminal_time_matches_likhtman_mcleish(Z):
    """τ_d/3Z³ = 1 − 3,38/√Z + 4,17/Z − 1,55/Z^1,5 (Likhtman, McLeish, 2002)."""
    t, mu = tube.tube_survival(Z, 3000, np.random.default_rng(3), (Z / 4)**2)
    tail = (mu < 0.3) & (mu > 0.05)
    td = -1 / np.polyfit(t[tail], np.log(mu[tail]), 1)[0] / tube.reptation_time(Z)
    assert td == pytest.approx(1 - 3.38 / Z**0.5 + 4.17 / Z - 1.55 / Z**1.5, rel=0.1)


def test_star_barrier():
    assert tube.star_barrier(1, 10) == pytest.approx(18.75)
    assert tube.star_barrier(1, 10, 1) == pytest.approx(6.25)
