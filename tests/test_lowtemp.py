import numpy as np
import pytest
import sympy as sp

from rti import lowtemp


def test_no_stiffening_gives_one():
    assert lowtemp.frost_coefficient_tension(1.0) == pytest.approx(1.0)
    assert lowtemp.frost_coefficient_modulus(1.0) == pytest.approx(1.0)


def test_inverse_roundtrip():
    for n in (1.3, 2.0, 7.0, 50.0):
        K = lowtemp.frost_coefficient_tension(n)
        assert lowtemp.stiffness_from_frost_coefficient(K) == pytest.approx(n, rel=1e-9)


def test_large_stiffness_asymptote():
    # при n → ∞ деформация мала: 3ε ≈ 1,75/n, т.е. K·n → 7/12
    lam, e = sp.symbols("lambda e", positive=True)
    lin = sp.series((lam - lam ** -2).subs(lam, 1 + e), e, 0, 2).removeO()
    assert sp.simplify(lin - 3 * e) == 0
    n = 1e4
    assert lowtemp.frost_coefficient_tension(n) * n == pytest.approx(7 / 12, rel=1e-3)


def test_method_A_below_method_B():
    for n in (1.5, 3.0, 10.0):
        assert lowtemp.frost_coefficient_tension(n) < lowtemp.frost_coefficient_modulus(n)


def test_recovery_coefficient():
    assert lowtemp.recovery_coefficient(10.0, 8.0, 10.0) == pytest.approx(1.0)
    assert lowtemp.recovery_coefficient(10.0, 8.0, 8.0) == pytest.approx(0.0)
    assert lowtemp.recovery_coefficient(10.0, 8.0, 8.5) == pytest.approx(0.25)


def test_bad_input():
    with pytest.raises(ValueError):
        lowtemp.frost_coefficient_tension(0.5)
    with pytest.raises(ValueError):
        lowtemp.stiffness_from_frost_coefficient(0.0)
