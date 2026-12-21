import numpy as np
import pytest

from rti.prony import (dynamic_moduli, fit_dynamic, log_spaced_times,
                       relaxation_modulus)


def test_single_maxwell_element():
    # один элемент Максвелла: G' = G'' при ωτ = 1, G(τ) = G/e
    Gp, Gpp = dynamic_moduli(1.0, 0.0, [2.0], [1.0])
    assert Gp == pytest.approx(1.0) and Gpp == pytest.approx(1.0)
    assert relaxation_modulus(1.0, 0.0, [2.0], [1.0]) == pytest.approx(2 / np.e)


def test_limits():
    Ge, Gi, ti = 0.5, [1.0, 2.0], [0.1, 10.0]
    # мгновенный модуль G_g = G_e + ΣG_i, равновесный — G_e
    assert relaxation_modulus(0.0, Ge, Gi, ti) == pytest.approx(3.5)
    assert relaxation_modulus(1e6, Ge, Gi, ti) == pytest.approx(0.5)
    Gp_hi, Gpp_hi = dynamic_moduli(1e8, Ge, Gi, ti)
    Gp_lo, _ = dynamic_moduli(1e-8, Ge, Gi, ti)
    assert Gp_hi == pytest.approx(3.5, rel=1e-6) and Gp_lo == pytest.approx(0.5, rel=1e-6)
    assert Gpp_hi < 1e-6


def test_shapes_and_validation():
    t = np.linspace(0, 1, 7)
    assert relaxation_modulus(t, 0, [1, 1], [1, 2]).shape == (7,)
    with pytest.raises(ValueError):
        relaxation_modulus(t, 0, [1, 1], [1])
    with pytest.raises(ValueError):
        dynamic_moduli(t, 0, [1], [-1])


def test_grid():
    tau = log_spaced_times(1e-2, 1e2, per_decade=1, margin=1)
    assert tau[0] == pytest.approx(1e-3) and tau[-1] == pytest.approx(1e3) and tau.size == 7


def test_fit_recovers_exact_series():
    # данные, порождённые рядом на той же сетке, восстанавливаются точно
    ti = np.logspace(-3, 3, 7)
    Gi = np.array([0.5, 0.8, 1.0, 0.6, 0.3, 0.2, 0.1])
    w = np.logspace(-2, 2, 30)
    Gp, Gpp = dynamic_moduli(w, 1.0, Gi, ti)
    Ge_fit, Gi_fit = fit_dynamic(w, Gp, Gpp, ti)
    assert Ge_fit == pytest.approx(1.0, rel=1e-6)
    np.testing.assert_allclose(Gi_fit, Gi, rtol=1e-5)
    assert np.all(Gi_fit >= 0)
