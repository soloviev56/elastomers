import numpy as np
import pytest
import sympy as sp

from rti import rheometry as rh


def test_biconical_torque_matches_integral():
    r, R, G, gam = sp.symbols("r R G gamma", positive=True)
    M = 2 * sp.integrate(2 * sp.pi * r**2 * G * gam, (r, 0, R))
    assert sp.simplify(M - 4 * sp.pi * R**3 / 3 * G * gam) == 0
    # численно: при θ = α сдвиг равен единице
    assert np.isclose(rh.biconical_strain(0.1, 0.1), 1.0)
    assert np.isclose(rh.biconical_torque(1e6, 0.05, 0.02, 0.1),
                      4 * np.pi * 0.02**3 / 3 * 1e6 * np.tan(0.05) / np.tan(0.1))


def test_characteristics_of_first_order_curve():
    ti, k, ML, dM = 2.0, 0.4, 2.0, 13.0
    t = np.linspace(0, 30, 30001)
    M = ML + dM * np.where(t > ti, 1 - np.exp(-k * (t - ti)), 0.0)
    c = rh.cure_characteristics(t, M)
    assert np.isclose(c["ML"], ML) and np.isclose(c["MH"], ML + dM, atol=1e-3)
    assert np.isclose(c["tc90"], ti + np.log(10) / k, atol=2e-3)
    assert np.isclose(c["tc50"], ti + np.log(2) / k, atol=2e-3)
    assert np.isclose(c["ts2"], ti - np.log(1 - 2 / dM) / k, atol=2e-3)
    assert np.isclose(c["CRI"], 100 / (c["tc90"] - c["ts2"]))
    # максимум скорости первого порядка — сразу после начала
    assert abs(c["t_max_rate"] - ti) < 0.01 and np.isclose(c["max_rate"], k * dM, rtol=1e-2)


def test_arrhenius_helpers_consistent():
    Ea = 90e3
    t2 = rh.arrhenius_time(10.0, 150.0, 170.0, Ea)
    assert t2 < 10.0
    assert np.isclose(rh.activation_energy(10.0, 150.0, t2, 170.0), Ea)
    assert np.isclose(rh.k10(Ea, 150.0), 10.0 / rh.arrhenius_time(10.0, 150.0, 160.0, Ea))


def test_model_curve_isothermal_is_analytic():
    t = np.linspace(0, 20, 20001)
    M, a = rh.model_curve(t, 160.0, T_ref_c=160.0, ti_ref=2.0, k_ref=0.4, Ea=90e3,
                          ML_ref=2.0, MH_minus_ML=13.0, E_visc=40e3)
    exact = np.where(t > 2.0, 1 - np.exp(-0.4 * (t - 2.0)), 0.0)
    assert np.abs(a - exact).max() < 2e-3
    # прогрев задерживает кривую
    T = rh.sample_temperature(t, 160.0, 25.0, 1.0)
    M2, a2 = rh.model_curve(t, T, T_ref_c=160.0, ti_ref=2.0, k_ref=0.4, Ea=90e3,
                            ML_ref=2.0, MH_minus_ML=13.0, E_visc=40e3)
    assert rh.cure_characteristics(t, M2)["tc90"] > rh.cure_characteristics(t, M)["tc90"]


def test_scorch_consumed_additivity():
    from rti.rheometry import scorch_consumed, arrhenius_time
    # изотермический случай: доля = t/t_s
    assert scorch_consumed([(5.0, 120.0)], 20.0, 120.0, 100e3) == pytest.approx(0.25)
    # разбиение на части не меняет результата
    whole = scorch_consumed([(6.0, 110.0)], 20.0, 120.0, 100e3)
    parts = scorch_consumed([(2.0, 110.0)] * 3, 20.0, 120.0, 100e3)
    assert whole == pytest.approx(parts)
    t110 = arrhenius_time(20.0, 120.0, 110.0, 100e3)
    assert whole == pytest.approx(6.0 / t110)
