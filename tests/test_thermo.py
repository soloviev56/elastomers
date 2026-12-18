import pytest

from rti import thermo


def test_thermal_diffusivity():
    a = thermo.thermal_diffusivity(0.3, 1100.0, 1900.0)
    assert a == pytest.approx(0.3 / (1100.0 * 1900.0))


def test_mixing_rule_linear():
    assert thermo.mixing_rule([1, 2, 3], [0.2, 0.3, 0.5]) == pytest.approx(2.3)
    # нормировка
    assert thermo.mixing_rule([10, 20], [2, 2]) == pytest.approx(15.0)


def test_density_mix_inverse_rule():
    rho = thermo.density_mix([1000.0, 2000.0], [0.5, 0.5])
    assert rho == pytest.approx(1.0 / (0.5 / 1000 + 0.5 / 2000))


def test_compound_thermophysics_consistency():
    recipe = {"НК": 100, "Техуглерод N339": 20}
    r = thermo.compound_thermophysics(recipe)
    w_nk, w_cb = 100 / 120, 20 / 120
    assert r["cp"] == pytest.approx(w_nk * 1830 + w_cb * 870)
    assert r["rho"] == pytest.approx(1 / (w_nk / 920 + w_cb / 1860))
    assert r["a"] == pytest.approx(r["k"] / (r["rho"] * r["cp"]))
    assert sum(r["vol_frac"].values()) == pytest.approx(1.0)


def test_compound_k_rules_ordering():
    recipe = {"НК": 100, "Техуглерод N339": 30}
    kl = thermo.compound_thermophysics(recipe, k_rule="linear")["k"]
    kg = thermo.compound_thermophysics(recipe, k_rule="geometric")["k"]
    kh = thermo.compound_thermophysics(recipe, k_rule="harmonic")["k"]
    assert kh <= kg <= kl + 1e-12


def test_compound_unknown_ingredient():
    with pytest.raises(KeyError):
        thermo.compound_thermophysics({"Нет такого": 10})


def test_maxwell_limits_and_bounds():
    import numpy as np
    import sympy as sp
    km, kf, x = sp.symbols("k_m k_f x", positive=True)
    k = km * (kf + 2 * km + 2 * x * (kf - km)) / (kf + 2 * km - x * (kf - km))
    # разбавленный предел: 1 + 3x(kf − km)/(kf + 2km)
    first = sp.simplify(sp.diff(k / km, x).subs(x, 0))
    assert sp.simplify(first - 3 * (kf - km) / (kf + 2 * km)) == 0
    assert sp.simplify(k.subs(x, 1) - kf) == 0
    assert sp.simplify(sp.limit(k / km, kf, sp.oo) - (1 + 2 * x) / (1 - x)) == 0
    phi = np.linspace(0, 0.6, 7)
    lo, hi = thermo.wiener_bounds(0.15, 5.0, phi)
    km_ = thermo.maxwell_conductivity(0.15, 5.0, phi)
    assert np.all(lo - 1e-12 <= km_) and np.all(km_ <= hi + 1e-12)
    assert thermo.maxwell_conductivity(0.15, np.inf, 0.2) == pytest.approx(0.15 * 1.4 / 0.8)


def test_plate_heating_time_matches_series():
    import numpy as np
    from rti import heat
    L, a = 0.01, 1e-7
    t = thermo.plate_heating_time(L, a, 0.1)
    Tc = heat.plate_center_temperature(np.array([t]), L, a, 20.0, 160.0)[0]
    assert (160.0 - Tc) / 140.0 == pytest.approx(0.1, rel=1e-3)


def test_cylinder_heat_buildup_solves_poisson():
    import sympy as sp
    r, R, q, k = sp.symbols("r R q k", positive=True)
    T = q * (R**2 - r**2) / (4 * k)               # T(R) = 0
    lap = sp.diff(r * sp.diff(T, r), r) / r
    assert sp.simplify(k * lap + q) == 0
    assert thermo.cylinder_heat_buildup(4.0, 1.0, 1.0) == pytest.approx(1.0)


def test_steam_saturation_if97_check_values():
    # контрольные значения IAPWS-IF97 (табл. 35 релиза): 300, 500, 600 K
    from rti.thermo import steam_saturation_pressure as ps
    assert abs(ps(300 - 273.15) / 0.353658941e-2 - 1) < 1e-8
    assert abs(ps(500 - 273.15) / 0.263889776e1 - 1) < 1e-8
    assert abs(ps(600 - 273.15) / 0.123443146e2 - 1) < 1e-8


def test_steam_saturation_temperature_inverse():
    from rti.thermo import steam_saturation_pressure as ps, steam_saturation_temperature as ts
    assert abs(ts(0.101325) - 99.97) < 0.01
    assert abs(ts(ps(151.3)) - 151.3) < 1e-6


def test_plate_heating_conv_limits():
    import numpy as np
    from rti.thermo import plate_heating_time, plate_heating_time_conv, plate_first_eigenvalue
    L, a, k = 0.01, 1.7e-7, 0.285
    assert abs(plate_heating_time_conv(L, a, k, 1e9, 0.05) / plate_heating_time(L, a, 0.05) - 1) < 1e-4
    # малые Bi: μ² → Bi, сосредоточенная ёмкость t = (ρc l/h)·ln(1/θ)
    mu = plate_first_eigenvalue(1e-4)
    assert abs(mu**2 / 1e-4 - 1) < 1e-4
    h = 0.05                 # Bi ≈ 9e-4
    t = plate_heating_time_conv(L, a, k, h, 0.05)
    assert abs(t / ((k / a) * (L / 2) / h * np.log(20)) - 1) < 1e-3


def test_dielectric_heating_power():
    from scipy.constants import epsilon_0
    from rti.thermo import dielectric_heating_power
    P = dielectric_heating_power(2.45e9, 1e4, 3.0, 0.1)
    assert abs(P - 2 * 3.141592653589793 * 2.45e9 * epsilon_0 * 0.3 * 1e8) < 1e-6 * P
