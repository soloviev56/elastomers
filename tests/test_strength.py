import numpy as np
import pytest
import sympy as sp
from scipy import constants

from rti import strength as s

# mpmath, вызываемый из SymPy, предупреждает об устаревшей внутренней функции;
# к проверяемому коду это не относится.
pytestmark = pytest.mark.filterwarnings("ignore:bitcount function is deprecated:DeprecationWarning")

R = constants.R


def test_zhurkov_strength_is_inverse_of_lifetime():
    U0, g = 188e3, 7.7e-4
    for T in (250.0, 293.15, 350.0):
        sig = s.zhurkov_strength(10.0, T, U0, g)
        assert s.zhurkov_lifetime(sig, T, U0, g) == pytest.approx(10.0, rel=1e-12)


def test_zhurkov_fit_recovers_parameters():
    U0, g, tau0 = 150e3, 5e-4, 1e-13
    sig, T = np.meshgrid([60e6, 80e6, 100e6], [280.0, 300.0, 320.0])
    tau = s.zhurkov_lifetime(sig, T, U0, g, tau0)
    U, gg, t0 = s.zhurkov_fit(sig.ravel(), T.ravel(), tau.ravel())
    assert U == pytest.approx(U0, rel=1e-8)
    assert gg == pytest.approx(g, rel=1e-8)
    assert t0 == pytest.approx(tau0, rel=1e-6)


def test_zhurkov_stress_rate_symbolic_and_numeric():
    t, tp, a, c, A = sp.symbols("t t_p a c A", positive=True)
    # 1/τ = A·e^{c t} при σ = σ̇t (A = e^{−U0/RT}/τ0, c = γσ̇/RT)
    damage = sp.integrate(A * sp.exp(c * t), (t, 0, tp))
    sol = sp.solve(sp.Eq(damage, 1), tp)[0]
    assert sp.simplify(sp.exp(c * sol) - (1 + c / A)) == 0
    # численно через общий критерий Бейли
    U0, g, T, rate = 120e3, 4e-4, 300.0, 1e6
    sig_p = s.zhurkov_strength_stress_rate(rate, T, U0, g)
    t_p = s.bailey_failure_time(lambda t: rate * t,
                                lambda x: s.zhurkov_lifetime(x, T, U0, g), 1e3)
    assert rate * t_p == pytest.approx(sig_p, rel=1e-6)


def test_bartenev_constant_rate_matches_bailey():
    C, b, U, T, E, er = 1e-3, 4.0, 50e3, 293.15, 2.0, 1e-2   # σ в МПа
    sp_ = s.bartenev_strength_strain_rate(E, er, T, C, b, U)
    t_p = s.bailey_failure_time(lambda t: E * er * t,
                                lambda x: s.bartenev_lifetime(x, T, C, b, U), 1e8)
    assert E * er * t_p == pytest.approx(sp_, rel=1e-6)
    assert s.bartenev_lifetime(s.bartenev_strength(100.0, T, C, b, U), T, C, b, U) \
        == pytest.approx(100.0)


def test_morse_max_force():
    r, r0, a, D = sp.symbols("r r0 a D", positive=True)
    V = D * (1 - sp.exp(-a * (r - r0)))**2
    F = sp.diff(V, r)
    r_star = sp.solve(sp.diff(F, r), r)[0]
    Fmax = sp.simplify(F.subs(r, r_star))
    k = sp.diff(V, r, 2).subs(r, r0)
    assert sp.simplify(Fmax - a * D / 2) == 0
    assert sp.simplify(k - 2 * a**2 * D) == 0
    assert s.morse_max_force(4.0, 2.0) == pytest.approx(1.0)


def test_strands_per_area_gaussian_mean_abs_projection():
    z, s2 = sp.symbols("z s2", positive=True)            # s2 = ⟨R²⟩/3
    pdf = sp.exp(-z**2 / (2 * s2)) / sp.sqrt(2 * sp.pi * s2)
    mean_abs = sp.simplify(2 * sp.integrate(z * pdf, (z, 0, sp.oo)))
    r2 = 3 * s2
    assert sp.simplify(mean_abs - sp.sqrt(2 * r2 / (3 * sp.pi))) == 0
    # численная проверка: отрезки со случайными центрами пересекают плоскость
    rng = np.random.default_rng(0)
    n, L = 200_000, 10.0
    Rz = rng.normal(0, 1.0, n)
    zc = rng.uniform(0, L, n)
    crossing = np.abs(zc - L / 2) < np.abs(Rz) / 2
    # пересечений на единицу площади = (n/L)·⟨|R_z|⟩, ⟨|R_z|⟩ = √(2/π) при ⟨R_z²⟩ = 1
    assert crossing.sum() * L / n == pytest.approx(np.sqrt(2 / np.pi), rel=0.02)
    assert s.strands_per_area(1.0, 3.0) == pytest.approx(constants.N_A * np.sqrt(2 / np.pi))


def test_weibull_weakest_link():
    m, s0 = 8.0, 10.0
    # выживание объёма 2V — произведение выживаний двух объёмов V
    for x in (5.0, 9.0, 12.0):
        assert s.weibull_survival(x, s0, m, V=2) == pytest.approx(s.weibull_survival(x, s0, m) ** 2)
    # медиана при V и 10V
    med = lambda V: s0 * (np.log(2) * 1.0 / V) ** (1 / m)
    assert s.weibull_size_effect(med(1.0), 1.0, 10.0, m) == pytest.approx(med(10.0))
