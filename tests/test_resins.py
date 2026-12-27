import numpy as np
import pytest

from rti import resins as rs
from rti.filled import guth_gold


def test_fox_limits_and_order():
    assert rs.fox([1, 0], [246, 368]) == pytest.approx(246)
    assert rs.fox([0.9, 0.1], [246, 368]) == pytest.approx(rs.fox([0.1, 0.9], [368, 246]))
    assert 246 < rs.fox([0.9, 0.1], [246, 368]) < 0.9 * 246 + 0.1 * 368


def test_novolac_against_atoms():
    # дифенилолметан: C13H12O2, 200,24 г/моль, 4 свободных положения
    M, f = rs.novolac(2)
    assert M == pytest.approx(200.24, abs=0.05) and f == 4


def test_donor_mass_balance():
    M, f = rs.novolac(5)
    d = rs.donor_full(5)
    assert 12 * d / rs.M_HMTA == pytest.approx(f / M)       # 6 CH2 по два конца
    d = rs.donor_full(5, "HMMM")
    assert 6 * d / rs.M_HMMM == pytest.approx(f / M)


@pytest.mark.parametrize("donor,g", [("HMTA", 2), ("HMMM", 6)])
def test_gel_by_branching(donor, g):
    # среднее число потомков одного звена в ветвящемся процессе равно единице
    f = rs.novolac(4)[1]
    r = rs.donor_gel(4, donor) / rs.donor_full(4, donor)
    assert r * (f - 1) * (g - 1) == pytest.approx(1)


@pytest.mark.parametrize("donor,g", [("HMTA", 2), ("HMMM", 6)])
def test_gel_by_simulation(donor, g):
    # случайное соединение: ниже порога наибольшая молекула мала, выше — равна доле геля
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rng = np.random.default_rng(1)
    n, N = 4, 20000
    f = rs.novolac(n)[1]
    rc = 1 / ((f - 1) * (g - 1))

    def largest(r):
        ends = int(r * N * f) // g * g
        sites = rng.permutation(N * f)[:ends] // f
        nodes = N + np.arange(ends) // g
        size = N + ends // g
        _, lab = connected_components(coo_matrix((np.ones(ends), (sites, nodes)), shape=(size, size)), directed=False)
        return np.bincount(lab[:N]).max() / N

    assert largest(0.7 * rc) < 0.03
    for k in (1.5, 3.0):
        want = float(rs.gel_fraction(k * rc * rs.donor_full(n, donor), n, donor))
        assert largest(k * rc) == pytest.approx(want, abs=0.02)
    assert float(rs.gel_fraction(0.7 * rc * rs.donor_full(n, donor), n, donor)) < 1e-6


def test_guth_gold_inverse():
    assert guth_gold(rs.guth_gold_fraction(2.06)) == pytest.approx(2.06)


def test_amounts():
    assert rs.ammonia(140.19) == pytest.approx(68.12)
    assert rs.methylol(10, 9.0) == pytest.approx(29.0, abs=0.05)
    assert rs.double_bonds(1.5) == pytest.approx(26.7, abs=0.1)
