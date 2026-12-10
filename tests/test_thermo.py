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
