import numpy as np
import sympy as sp
from scipy.integrate import quad

from rti import indentation as ind


def _sneddon(fprime, a, Es=1.0):
    """Общие формулы Снеддона (1965) численно: h = a∫f'(ax)/√(1−x²)dx,
    F = 2E*a²∫x²f'(ax)/√(1−x²)dx, f' = df/dr."""
    h = a * quad(lambda x: fprime(a * x) / np.sqrt(1 - x**2), 0, 1, limit=200)[0]
    F = 2 * Es * a**2 * quad(lambda x: x**2 * fprime(a * x) / np.sqrt(1 - x**2), 0, 1,
                             limit=200)[0]
    return h, F


def test_sneddon_sphere_and_cone_symbolic():
    x, a, k, R, Es = sp.symbols("x a k R E_s", positive=True)
    w = 1 / sp.sqrt(1 - x**2)
    # шар: f'(r) = r/R
    h = a * sp.integrate(a * x / R * w, (x, 0, 1))
    F = 2 * Es * a**2 * sp.integrate(x**2 * a * x / R * w, (x, 0, 1))
    assert sp.simplify(h - a**2 / R) == 0
    assert sp.simplify(F - 4 * Es * a**3 / (3 * R)) == 0
    # конус: f'(r) = k
    h = a * sp.integrate(k * w, (x, 0, 1))
    F = 2 * Es * a**2 * sp.integrate(x**2 * k * w, (x, 0, 1))
    assert sp.simplify(F.subs(a, sp.solve(sp.Eq(h, sp.Symbol("h")), a)[0])
                       - 2 * Es * sp.Symbol("h")**2 / (sp.pi * k)) == 0


def test_hertz_and_inverse():
    R, E, h = 1.25, 3.0, 0.4
    F = ind.sphere_force(h, R, E)
    assert np.isclose(ind.sphere_depth(F, R, E), h)
    assert np.isclose(F, 4 / 3 * 4 / 3 * E * np.sqrt(R) * h**1.5)


def test_truncated_cone_matches_numeric_sneddon():
    b, th = 0.4, np.radians(17.5)
    k = 1 / np.tan(th)
    for a in (0.45, 0.6, 1.2):
        h_num, F_num = _sneddon(lambda r: k if r > b else 0.0, a)
        assert np.isclose(ind.truncated_cone_depth(a, b, th), h_num, rtol=1e-6)
        assert np.isclose(ind.truncated_cone_force(a, b, th, 1.0, nu=0.0), F_num, rtol=1e-6)


def test_truncated_cone_limits():
    b, th = 0.4, np.radians(17.5)
    # малая глубина — плоский штамп
    h = 1e-5
    assert np.isclose(ind.truncated_cone_stiffness(h, b, th),
                      ind.flat_punch_force(h, b, 1.0), rtol=1e-3)
    # большая глубина — острый конус
    h = 2e3
    assert np.isclose(ind.truncated_cone_stiffness(h, b, th),
                      ind.cone_force(h, th, 1.0), rtol=1e-2)


def test_gent_formula():
    # значения из линейной формы F = c·E·h, c = 1,3746 мм
    for S in (30, 50, 70):
        F = ind.shore_a_spring_force(S)
        assert np.isclose(ind.gent_modulus(S), F / (1.37458 * ind.shore_a_depth(S)), rtol=1e-4)
    assert np.isclose(ind.shore_a_from_gent(ind.gent_modulus(55.0)), 55.0)
    assert np.isclose(ind.shore_a_spring_force(0), 0.549, atol=1e-3)
    # при малой твёрдости теория усечённого конуса близка к Генту
    assert abs(ind.shore_a_modulus_truncated_cone(20) / ind.gent_modulus(20) - 1) < 0.05
