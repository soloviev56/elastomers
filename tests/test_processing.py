"""Тесты rti.processing: течение между пластинами и безразмерные числа."""
import numpy as np
import pytest

from rti import processing as pr


def test_newtonian_flow_rate_and_closed_outlet():
    V, H, mu = 0.25, 5e-3, 82.7           # пример 10.1 Тадмора и Гогоса (V = 0,25 м/с)
    g_max = pr.closed_outlet_gradient(V, H, mu)
    assert g_max * 0.1 == pytest.approx(4.962e5, rel=1e-4)
    assert pr.plate_flow_newtonian(V, H, mu, g_max) == pytest.approx(0.0, abs=1e-15)
    assert pr.plate_flow_newtonian(V, H, mu, g_max / 2) == pytest.approx(3.125e-4)


def test_newtonian_profile_limits():
    xi = np.linspace(0, 1, 11)
    assert np.allclose(pr.velocity_profile_newtonian(xi, 0.0), xi)
    u = pr.velocity_profile_newtonian(xi, -1.0)          # закрытый выход
    assert np.trapezoid(u, xi) == pytest.approx(0.0, abs=1e-2)


@pytest.mark.parametrize("G", [-0.5, 0.2, 0.7])
def test_power_law_reduces_to_newtonian(G):
    q, _ = pr.plate_flow_power_law(1.0, G)
    assert q == pytest.approx(1 - G, rel=1e-9)


@pytest.mark.parametrize("n,G", [(0.5, 0.3), (0.2, 0.3), (0.2, -0.4)])
def test_power_law_profile_consistent(n, G):
    q, u = pr.plate_flow_power_law(n, G)
    xi = np.linspace(0, 1, 401)
    prof = u(xi)
    assert prof[0] == pytest.approx(0, abs=1e-12) and prof[-1] == pytest.approx(1, rel=1e-8)
    assert 2 * np.trapezoid(prof, xi) == pytest.approx(q, rel=1e-3)
    # уравнение движения: |u'|^(n-1) u' линейно по ξ с наклоном 6G
    du = np.gradient(prof, xi)
    tau = np.sign(du) * np.abs(du) ** n
    slope = np.polyfit(xi[20:-20], tau[20:-20], 1)[0]
    assert slope == pytest.approx(6 * G, rel=2e-2)


def test_closed_outlet_shear_thinning_lowers_pressure():
    assert pr.closed_outlet_G(1.0) == pytest.approx(1.0, rel=1e-9)
    g05, g02 = pr.closed_outlet_G(0.5), pr.closed_outlet_G(0.2)
    assert 1.0 > g05 > g02 > 0.3


def test_numbers_and_heating():
    assert pr.reynolds(1000, 1, 0.01, 1e-3) == pytest.approx(1e4)
    assert pr.peclet(1, 1, 1000, 4000, 0.5) == pytest.approx(8e6)
    assert pr.brinkman(1e4, 1, 0.25, 10) == pytest.approx(4e3)
    assert pr.viscous_heating_power_law(1e5, 1.0, 10) == pytest.approx(1e7)
    assert pr.adiabatic_heating_rate(1.5e6, 1000, 1500) == pytest.approx(1.0)
    assert pr.viscosity_temperature_scale(8.314462618 * 100**2, 100) == pytest.approx(1.0)
    assert pr.scale_factor(8, 1) == pytest.approx(2.0)
