import numpy as np
import pytest
from rti import electro as el


def test_debye_limits_and_peak():
    tau = 1e-4
    e, l = el.debye(1 / (2 * np.pi * tau), 10, 3, tau)
    assert e == pytest.approx(6.5) and l == pytest.approx(3.5)
    assert el.debye(1e-6, 10, 3, tau)[0] == pytest.approx(10)
    assert el.debye(1e12, 10, 3, tau)[0] == pytest.approx(3)


def test_conduction_loss_matches_heat():
    """Тепло от проводимости E²/ρ равно ωε₀ε tg δ E²."""
    rho, eps, E = 1e9, 3.0, 2e6
    assert el.loss_power(50, E, eps, el.conduction_loss(50, rho, eps)) == pytest.approx(E**2 / rho)


def test_coaxial_field_integral_and_optimum():
    r1, r2, U = 2e-3, 6e-3, 1e4
    r = np.linspace(r1, r2, 20001)
    assert np.trapezoid(el.coaxial_field(r, U, r1, r2), r) == pytest.approx(U, rel=1e-6)
    a = np.linspace(0.1, 0.9, 801) * r2          # наименьшее поле у жилы при r2/r1 = e
    assert r2 / a[np.argmin(el.coaxial_field(a, U, a, r2))] == pytest.approx(np.e, rel=0.01)


def test_void_field():
    assert el.void_field(1.0, 4) == 4
    assert el.void_field(1.0, 1e9, "sphere") == pytest.approx(1.5)


def test_volume_fraction_roundtrip():
    assert el.phr_for(el.volume_fraction(40, 920), 920) == pytest.approx(40)


def test_percolation():
    assert el.percolation(0.1, 0.12, 100) == 0
    assert el.percolation(1.0, 0.12, 100) == pytest.approx(100)
    assert el.janzen_threshold(1.53) < el.janzen_threshold(1.03) < 0.16
    assert el.tube_resistance(2.0, 1.0, 0, 1 / np.sqrt(np.pi)) == pytest.approx(2.0)
