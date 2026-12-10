import numpy as np
import pytest
from scipy.optimize import brentq

from rti import elasticity as el


def test_modulus_roundtrip():
    G = el.shear_modulus(200.0, 298.15)
    assert G == pytest.approx(200 * 8.314462618 * 298.15)
    assert el.chains_from_modulus(G, 298.15) == pytest.approx(200.0)


def test_stress_is_derivative_of_energy():
    lam = np.linspace(1.05, 4, 30)
    h = 1e-6
    dW = (el.strain_energy_uniaxial(lam + h, 1.0) - el.strain_energy_uniaxial(lam - h, 1.0)) / (2 * h)
    np.testing.assert_allclose(dW, el.nominal_stress_uniaxial(lam, 1.0), rtol=1e-6)


def test_small_strain_young_modulus_is_3G():
    eps = 1e-6
    assert el.nominal_stress_uniaxial(1 + eps, 1.0) / eps == pytest.approx(3.0, rel=1e-5)


@pytest.mark.parametrize("beta", [3e-4, 6.6e-4, 1.2e-3])
def test_inversion_point_matches_numerical_root(beta):
    T, L0, nR = 300.0, 0.1, 1.0      # отсчёт при той же температуре: v = 1

    def dFdT(L):
        h = 1e-3
        return (el.force_fixed_length(T + h, L, L0, T, beta, nR)
                - el.force_fixed_length(T - h, L, L0, T, beta, nR)) / (2 * h)

    lam_num = brentq(dFdT, 1.0001 * L0, 1.5 * L0) / L0
    assert lam_num == pytest.approx(el.inversion_extension(beta, T), rel=1e-6)


def test_energetic_fraction_recovers_model():
    # Напряжение на свободное сечение при постоянной кратности:
    # σ ∝ T·v^(−1/3)/⟨r²⟩₀(T); при ⟨r²⟩₀ ∝ exp(−a/T) получаем f_e/f = T·dln⟨r²⟩₀/dT = a/T
    beta_v, a = 6.6e-4, 40.0
    T = np.linspace(290, 350, 7)
    f = T * np.exp(a / T) * (1 + beta_v * (T - 300)) ** (-1 / 3)
    fe = el.energetic_fraction(T, f, beta_v, at="ratio")
    assert fe == pytest.approx(a / T.mean(), rel=1e-2)


def test_ideal_rubber_has_zero_energetic_fraction_at_fixed_length():
    beta_v = 6.6e-4
    T = np.linspace(290, 330, 9)
    lam = 2.0                          # относительно свободной длины при 310 K
    L = lam * 0.1 * (1 + beta_v * (T.mean() - 300)) ** (1 / 3)
    F = el.force_fixed_length(T, L, 0.1, 300, beta_v, 1.0)
    fe = el.energetic_fraction(T, F, beta_v, lam=lam, at="length")
    assert abs(fe) < 2e-3


def test_free_length_grows_as_cube_root_of_volume():
    beta_v, T = 6.6e-4, 350.0
    L_free = 0.1 * (1 + beta_v * 50) ** (1 / 3)
    assert el.force_fixed_length(T, L_free, 0.1, 300.0, beta_v, 1.0) == pytest.approx(0.0, abs=1e-12)
