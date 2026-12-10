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
