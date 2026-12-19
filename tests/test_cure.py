import numpy as np
import pytest

from rti import cure


A, Ea, N = 1e8, 90000.0, 1.0


def test_arrhenius_increases_with_temperature():
    k1 = cure.arrhenius_rate(100.0, A, Ea)
    k2 = cure.arrhenius_rate(150.0, A, Ea)
    assert k2 > k1 > 0


def test_isothermal_first_order_matches_formula():
    t = np.array([0.0, 100.0, 1000.0])
    k = cure.arrhenius_rate(150.0, A, Ea)
    a = cure.cure_degree_isothermal(t, 150.0, A, Ea, n=1.0)
    assert a[0] == pytest.approx(0.0)
    np.testing.assert_allclose(a, 1 - np.exp(-k * t), rtol=1e-9)
    assert np.all((a >= 0) & (a <= 1))


def test_isothermal_second_order_matches_formula():
    t = np.array([0.0, 200.0, 2000.0])
    k = cure.arrhenius_rate(150.0, A, Ea)
    a = cure.cure_degree_isothermal(t, 150.0, A, Ea, n=2.0)
    expected = 1 - 1.0 / (1.0 + k * t)
    np.testing.assert_allclose(a, expected, rtol=1e-9)


def test_scorch_time_reference_and_shift():
    assert cure.scorch_time(150.0, 60.0, Ea, 150.0) == pytest.approx(60.0)
    assert cure.scorch_time(170.0, 60.0, Ea, 150.0) < 60.0


def test_kamal_sourour_monotonic_and_saturates():
    t = np.linspace(0, 5000, 200)
    a = cure.kamal_sourour_alpha(t, 150.0, A1=1e7, E1=Ea, A2=1e9, E2=Ea,
                                 m=1.0, n=1.5)
    assert a[0] == pytest.approx(0.0)
    assert np.all(np.diff(a) >= -1e-9)
    assert a[-1] > 0.5
    assert np.all((a >= 0) & (a <= 1))


def test_time_to_alpha():
    t = np.array([0.0, 10.0, 20.0])
    a = np.array([0.0, 0.8, 1.0])
    assert cure.time_to_alpha(t, a, 0.9) == pytest.approx(15.0)


def test_slab_pure_conduction_reaches_mold():
    t = np.linspace(0, 9000, 200)
    r = cure.slab_temp_cure_profile(t, thickness=0.01, n_nodes=11,
                                    T_mold_c=150.0, T_init_c=20.0,
                                    A=A, Ea=Ea, n=1.0,
                                    k=0.3, rho=1100.0, cp=1900.0, dH=0.0)
    Tc = r["T"][:, r["T"].shape[1] // 2]
    assert r["T"][-1, 0] == pytest.approx(150.0, abs=1e-6)
    assert r["T"][-1, -1] == pytest.approx(150.0, abs=1e-6)
    assert Tc[-1] > 149.0
    assert r["alpha"][-1, r["alpha"].shape[1] // 2] > 0.99


def test_slab_exotherm_heats_center():
    # инициала и формы при температуре формы -> нагрев только за счёт экзотермы
    t = np.linspace(0, 600, 150)
    r = cure.slab_temp_cure_profile(t, thickness=0.05, n_nodes=11,
                                    T_mold_c=150.0, T_init_c=150.0,
                                    A=1e9, Ea=Ea, n=1.0,
                                    k=0.3, rho=1100.0, cp=1900.0, dH=20000.0)
    center = r["T"][:, r["T"].shape[1] // 2]
    assert center.max() > 150.5
    assert center[0] == pytest.approx(150.0, abs=1e-6)


def test_reversion_degree_limits_and_ode():
    from rti import cure
    tau = np.linspace(0, 50, 5001)
    x = cure.reversion_degree(tau, 0.5, 0.02)
    # решение dx/dτ = k e^{−kτ} − kr x
    dx = np.gradient(x, tau)
    assert np.allclose(dx[1:-1], (0.5 * np.exp(-0.5 * tau) - 0.02 * x)[1:-1], atol=1e-4)
    assert np.allclose(cure.reversion_degree(tau, 0.5, 0.0), 1 - np.exp(-0.5 * tau))
    assert cure.reversion_degree(-1.0, 0.5, 0.02) == 0.0


def test_kamal_sourour_iso_first_order_limit():
    from rti import cure
    t = np.linspace(0, 10, 101)
    a = cure.kamal_sourour_iso(t, 0.3, 0.0, 1.0, 1.0)
    assert np.allclose(a, 1 - np.exp(-0.3 * t), atol=1e-6)


def test_coran_dis_time_symmetric():
    from rti import cure
    assert cure.coran_dis_time(0.1, 0.5) == pytest.approx(np.log(5) / 0.4)
    assert cure.coran_dis_time(0.5, 0.1) == pytest.approx(cure.coran_dis_time(0.1, 0.5))


def test_arrhenius_fit_recovers_parameters():
    from rti import cure
    T = np.array([140.0, 150.0, 160.0, 170.0])
    k = 1e10 * np.exp(-90e3 / (cure.R_GAS * (T + 273.15)))
    f = cure.arrhenius_fit(T, k)
    assert f["E"] == pytest.approx(90e3, rel=1e-9) and f["lnA"] == pytest.approx(np.log(1e10))
    g = cure.arrhenius_fit(T, k * np.array([1.01, 0.99, 1.02, 0.98]), T_ref_c=155.0)
    h = cure.arrhenius_fit(T, k * np.array([1.01, 0.99, 1.02, 0.98]))
    assert abs(g["corr"]) < 0.2 and h["corr"] > 0.99
