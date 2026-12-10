"""Проверка чисел и соглашений со страницы conventions.qmd.

Если меняются конвенции, сначала меняется этот файл: тесты фиксируют
значения страницы «Конвенции» в исполняемом виде.
"""

import math

from scipy import constants as c


def close(a, b, rel=1e-3):
    return math.isclose(a, b, rel_tol=rel)


def test_constants_quoted_on_page():
    assert close(c.R, 8.314)
    assert close(c.k, 1.381e-23)
    assert close(c.N_A, 6.022e23)


def test_celsius_to_kelvin_offset():
    assert c.convert_temperature(0.0, "Celsius", "Kelvin") == 273.15


def test_incompressible_young_modulus_is_three_shear_moduli():
    # E = 2G(1 + ν_P) при коэффициенте Пуассона 1/2
    G = 0.5
    assert close(2 * G * (1 + 0.5), 3 * G, rel=1e-12)


def test_true_stress_from_nominal_for_incompressible():
    # σ_t = F/A, A = A0/λ при постоянном объёме ⇒ σ_t = λσ
    F, A0, lam = 10.0, 2.0, 1.7
    assert close(F / (A0 / lam), lam * F / A0, rel=1e-12)


def test_mpa_is_n_per_mm2():
    assert close(1e6 * 1e-6, 1.0)      # 1 МПа · 1 мм² = 1 Н
