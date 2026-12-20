import numpy as np
import pytest

from rti import hyperelastic as he

LAM = np.array([1.2, 2.0, 3.5])


def test_neo_hooke_closed_forms():
    G = 0.4
    assert he.neo_hooke(LAM, "UT", G / 2) == pytest.approx(G * (LAM - LAM**-2))
    assert he.neo_hooke(LAM, "ET", G / 2) == pytest.approx(G * (LAM - LAM**-5))
    assert he.neo_hooke(LAM, "PS", G / 2) == pytest.approx(G * (LAM - LAM**-3))


def test_mooney_rivlin_uniaxial_and_reduced_stress():
    C1, C2 = 0.2, 0.1
    P = he.mooney_rivlin(LAM, "UT", C1, C2)
    assert P == pytest.approx(2 * (LAM - LAM**-2) * (C1 + C2 / LAM))
    assert he.mooney_reduced_stress(LAM, P) == pytest.approx(C1 + C2 / LAM)


def test_ogden_reduces_to_mooney_rivlin():
    # μ₁ = 2C₁, α₁ = 2; μ₂ = −2C₂, α₂ = −2 (Бартенев, Френкель, разд. VII.2)
    C1, C2 = 0.2, 0.1
    for mode in he.MODES:
        assert he.ogden(LAM, mode, [2 * C1, -2 * C2], [2, -2]) == pytest.approx(
            he.mooney_rivlin(LAM, mode, C1, C2))


def test_small_strain_modulus_and_limits():
    eps = 1e-5
    lam = np.array([1 + eps])
    # начальный наклон одноосного растяжения = 3G = E
    assert he.yeoh(lam, "UT", 0.2, 0.01, 0.001)[0] / eps == pytest.approx(3 * 0.4, rel=1e-3)
    assert he.gent(lam, "UT", 0.4, 80.0)[0] / eps == pytest.approx(1.2, rel=1e-3)
    assert he.gent(LAM, "UT", 0.4, 1e9) == pytest.approx(he.neo_hooke(LAM, "UT", 0.2))
    assert he.arruda_boyce(LAM, "UT", 0.4, 1e6) == pytest.approx(he.neo_hooke(LAM, "UT", 0.2), rel=1e-4)


def test_inverse_langevin():
    x = np.array([0.5, 2.0, 10.0])
    y = 1 / np.tanh(x) - 1 / x
    assert he.inverse_langevin(y) == pytest.approx(x, rel=1e-8)
