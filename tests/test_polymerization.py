import numpy as np
import pytest

from rti import polymerization as pm


def test_steady_state_balance():
    Ri, kt = 1e-8, 3.6e7
    R = pm.steady_radicals(Ri, kt)
    assert 2 * kt * R**2 == pytest.approx(Ri)


def test_kinetic_chain_length_definition():
    kp, M, Ri, kt = 176.0, 5.0, 7.2e-9, 3.6e7
    nu = pm.kinetic_chain_length(kp, M, Ri, kt)
    assert nu == pytest.approx(kp * M / (2 * np.sqrt(kt * Ri / 2)))


def test_xn_limits():
    assert pm.xn_from_nu(100, 1.0) == pytest.approx(200)
    assert pm.xn_from_nu(100, 0.0) == pytest.approx(100)


def test_mayo_and_regulator():
    assert pm.mayo(1e5, 3.0, 0.0) == pytest.approx(1e5)
    assert 1 / pm.mayo(1e5, 3.0, 1e-3) == pytest.approx(1e-5 + 3e-3)
    assert pm.regulator_left(0.5, 1.0) == pytest.approx(0.5)
    assert pm.regulator_left(0.0, 3.0) == pytest.approx(1.0)


def test_smith_ewart():
    N = 1e18
    assert pm.smith_ewart_radicals(N) == pytest.approx(0.5e18 / 6.02214076e23)
    # частота входа 0,01 с⁻¹ ⇒ X_n = k_p[M]/0,01
    Ri = 0.01 * N / 6.02214076e23
    assert pm.smith_ewart_xn(100.0, 5.0, Ri, N) == pytest.approx(5e4)


def test_mwd_dispersity():
    rng = np.random.default_rng(0)
    p = 1 - 1e-3
    xn, xw = pm.averages(pm.chain_lengths_mc(p, 200_000, rng))
    assert xw / xn == pytest.approx(2.0, rel=0.02)
    xn, xw = pm.averages(pm.chain_lengths_mc(p, 200_000, rng, combination=True))
    assert xw / xn == pytest.approx(1.5, rel=0.02)


def test_arrhenius():
    assert pm.arrhenius(1.0, 0.0, 300.0) == 1.0
    k1, k2 = pm.arrhenius(1e8, 40e3, 300.0), pm.arrhenius(1e8, 40e3, 310.0)
    assert np.log(k2 / k1) == pytest.approx(40e3 / 8.314462618 * (1 / 300 - 1 / 310))


def test_mayo_lewis_limits():
    assert pm.instant_composition(0.3, 1.0, 1.0) == pytest.approx(0.3)        # статистическая
    assert pm.instant_composition(0.3, 0.0, 0.0) == pytest.approx(0.5)        # чередование
    f = pm.azeotrope(0.35, 0.05)
    assert pm.instant_composition(f, 0.35, 0.05) == pytest.approx(f)
    assert pm.azeotrope(1.39, 0.78) is None


def test_mayo_lewis_sequence_consistency():
    # Доля звеньев 1 в марковской цепи с p11, p22 совпадает с уравнением Майо–Льюиса
    f1, r1, r2 = 0.62, 1.39, 0.78
    p11, p22 = pm.sequence_probabilities(f1, r1, r2)
    F1 = (1 - p22) / ((1 - p11) + (1 - p22))
    assert F1 == pytest.approx(pm.instant_composition(f1, r1, r2))


def test_drift_mass_balance_and_monte_carlo():
    rng = np.random.default_rng(3)
    f10, r1, r2, X = 0.4, 0.35, 0.05, 0.8
    f1, F1, Fbar = pm.composition_drift(f10, r1, r2, [X])
    # моделирование: N молекул мономера расходуются по одной согласно F1 текущей смеси
    n1, n2 = 40_000, 60_000
    n_tot, used1 = n1 + n2, 0
    while n1 + n2 > (1 - X) * n_tot:
        p = pm.instant_composition(n1 / (n1 + n2), r1, r2)
        if rng.random() < p:
            n1 -= 1; used1 += 1
        else:
            n2 -= 1
    assert Fbar[0] == pytest.approx(used1 / (X * n_tot), abs=0.01)
    assert f1[0] == pytest.approx(n1 / (n1 + n2), abs=0.01)


def test_drift_mass_units():
    M1, M2 = 54.09, 53.06
    # у азеотропа состав не меняется
    f_az = pm.azeotrope(0.35, 0.05)
    w_az = (1 - f_az) * M2 / ((1 - f_az) * M2 + f_az * M1)
    inst, cum = pm.composition_drift_mass(w_az, 0.35, 0.05, [0.1, 0.5, 0.9], M1, M2)
    assert np.allclose(inst, w_az, atol=1e-6) and np.allclose(cum, w_az, atol=1e-6)
    # баланс массы: при почти полной конверсии накопленный состав → загрузка
    inst, cum = pm.composition_drift_mass(0.18, 0.35, 0.05, [0.0, 0.99], M1, M2)
    assert abs(cum[1] - 0.18) < 2e-3
    # в начале мгновенный и накопленный составы совпадают
    assert abs(inst[0] - cum[0]) < 1e-9
    # при равных молярных массах массовая конверсия равна мольной
    f1, F1, Fbar = pm.composition_drift(0.7, 0.35, 0.05, [0.6])
    inst, cum = pm.composition_drift_mass(0.3, 0.35, 0.05, [0.6], 50.0, 50.0)
    assert abs(cum[0] - (1 - Fbar[0])) < 1e-4


def test_living_averages_against_simulation():
    # инициирование медленнее роста вдвое: прямой розыгрыш начала и длины цепей
    rng = np.random.default_rng(5)
    u, r = 6.0, 0.5
    start = rng.exponential(1 / r, 400_000)
    s = u - start[start < u]
    x = 1 + rng.poisson(s)
    xn, xw, used = pm.living_averages(u, r)
    assert used == pytest.approx(len(s) / 400_000, abs=3e-3)
    assert xn == pytest.approx(x.mean(), rel=5e-3)
    assert xw == pytest.approx((x**2).mean() / x.mean(), rel=5e-3)


def test_living_limits():
    xn, xw, used = pm.living_averages(99.0)
    assert xn == 100 and used == 1 and xw / xn == pytest.approx(1 + 99 / 100**2)
    fast = pm.living_averages(99.0, 1e4)
    assert np.allclose(fast, (xn, xw, 1), rtol=1e-3)
    # очень медленное инициирование: цепи начинаются равномерно, X_w/X_n → 4/3
    xn, xw, _ = pm.living_averages(1e4, 1e-8)
    assert xw / xn == pytest.approx(4 / 3, rel=1e-3)
    for r in (np.inf, 0.1):
        u = pm.living_progress(500, r)
        xn, _, used = pm.living_averages(u, r)
        assert xn * used == pytest.approx(500)


def test_unimer_orders():
    for n in (2, 4):
        c = pm.unimer(1e-3, 1e-12, n)
        assert c + n * c**n / 1e-12 == pytest.approx(1e-3)
        order = np.log(pm.unimer(2e-3, 1e-14, n) / pm.unimer(1e-3, 1e-14, n)) / np.log(2)
        assert order == pytest.approx(1 / n, abs=0.01)
        assert pm.unimer(1e-9, 1e3, n) == pytest.approx(1e-9, rel=1e-6)
