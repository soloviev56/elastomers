import numpy as np
import pytest
from scipy.integrate import dblquad

from rti import friction as fr


def test_ploughing_equals_front_half_work():
    """Работа давления Герца на передней половине пятна: ∬ p(r)·(x/R) dA = (3/16)·N·a/R."""
    N, R, E = 5.0, 0.01, 5e6
    a = fr.hertz_radius(N, R, E)
    p0 = 1.5 * N / (np.pi * a**2)
    F, _ = dblquad(lambda r, th: p0 * np.sqrt(max(0, 1 - (r / a) ** 2)) * r * np.cos(th) / R * r,
                   -np.pi / 2, np.pi / 2, 0, a)
    assert fr.ploughing(N, R, E, 1.0) == pytest.approx(F / N, rel=1e-4)


def test_greenwood_tabor_constant():
    """В форме Гринвуда–Тейбора коэффициент равен 0,17."""
    assert fr.ploughing(1, 1, 1, 1, nu=0) == pytest.approx(0.17, abs=0.001)


def test_sine_friction_direct():
    """Среднее p·dh/dx по периоду при давлении на границе полного контакта."""
    q, h, Es = 2e3, 5e-5, 4e6 * np.exp(0.6j)
    x = np.linspace(0, 2 * np.pi / q, 20001)[:-1]
    p1 = np.real(Es * q / 2 * h * np.exp(1j * q * x))
    slope = np.real(1j * q * h * np.exp(1j * q * x))
    mu = abs(np.mean(p1 * slope)) / (abs(Es) * q * h / 2)
    assert mu == pytest.approx(fr.sine_friction(Es, q * h), rel=1e-6)


def test_equivalent_temperature_identity_and_direction():
    assert fr.equivalent_temperature(50, 10, 10, -40) == pytest.approx(50)
    assert fr.equivalent_temperature(50, 1e6, 10, -40) < 10


def test_adhesive_falls_with_load():
    m = [fr.adhesive(N, 0.01, 5e6, 1e6) for N in (1, 8)]
    assert m[0] / m[1] == pytest.approx(2)
