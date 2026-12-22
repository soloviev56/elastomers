import math

import numpy as np
import pytest

from rti import structure as st


def test_formula_mass_monomers():
    assert st.formula_mass("C5H8") == pytest.approx(68.12, abs=0.01)     # изопрен
    assert st.formula_mass("C4H6") == pytest.approx(54.09, abs=0.01)     # бутадиен
    assert st.formula_mass("C8H8") == pytest.approx(104.15, abs=0.01)    # стирол
    assert st.formula_mass("C3H3N") == pytest.approx(53.06, abs=0.01)    # акрилонитрил
    assert st.formula_mass("C2H6OSi") == pytest.approx(74.15, abs=0.01)  # звено ПДМС
    assert st.formula_mass("ZnO") == pytest.approx(81.38, abs=0.01)
    assert st.formula_mass("C6H12N2S4Zn") == pytest.approx(305.8, abs=0.1)  # ДМДТКЦ
    with pytest.raises(ValueError):
        st.formula_mass("Xx2")


def test_mass_mole_roundtrip():
    m = [54.09, 104.15]
    x = st.mole_fractions([0.765, 0.235], m)
    assert x.sum() == pytest.approx(1)
    assert st.mass_fractions(x, m) == pytest.approx([0.765, 0.235])


def test_iodine_value_natural_rubber():
    assert st.iodine_value(st.formula_mass("C5H8")) == pytest.approx(372.6, abs=0.1)


def test_bernoulli_runs_normalised_and_mean():
    p = 0.3
    n = np.arange(1, 400)
    assert st.bernoulli_run_number_fraction(n, p).sum() == pytest.approx(1)
    assert (n * st.bernoulli_run_number_fraction(n, p)).sum() == pytest.approx(st.bernoulli_mean_run(p))
    assert st.bernoulli_unit_fraction_in_runs(n, p).sum() == pytest.approx(1)


def test_run_lengths_simulation_matches_theory():
    rng = np.random.default_rng(0)
    seq = st.random_sequence(200_000, 0.4, rng)
    runs = st.run_lengths(seq)
    assert runs.sum() == seq.sum()
    assert runs.mean() == pytest.approx(st.bernoulli_mean_run(0.4), rel=0.02)


def test_run_lengths_simple():
    assert list(st.run_lengths([1, 1, 0, 1, 0, 0, 1, 1, 1])) == [2, 1, 3]


def test_triads_sum_to_one():
    mm, mr, rr = st.bernoulli_triads(0.7)
    assert mm + mr + rr == pytest.approx(1)
    assert mr ** 2 == pytest.approx(4 * mm * rr)   # признак бернуллиевской статистики


def test_sol_fraction_equations():
    assert st.sol_fraction_monodisperse(0.8) == 1.0
    s = st.sol_fraction_monodisperse(2.0)
    assert s == pytest.approx(math.exp(-2.0 * (1 - s)))
    assert 0 < s < 1
    sw = st.sol_fraction_most_probable(4.0)
    assert sw + math.sqrt(sw) == pytest.approx(0.5)


def test_crosslink_simulation_gel_fraction():
    rng = np.random.default_rng(3)
    n_chains, x = 20_000, 50
    lengths = np.full(n_chains, x)
    gamma = 2.0                                  # сшитых звеньев на цепь
    g = st.crosslink_chains(lengths, int(gamma * n_chains / 2), rng)
    assert g == pytest.approx(1 - st.sol_fraction_monodisperse(gamma), abs=0.02)


def test_unit_fraction_in_runs_at_least_matches_sum():
    p, L = 0.7, 4
    n = np.arange(L, 2000)
    exact = st.bernoulli_unit_fraction_in_runs(n, p).sum()
    assert st.unit_fraction_in_runs_at_least(L, p) == pytest.approx(exact)
    assert st.unit_fraction_in_runs_at_least(1, p) == pytest.approx(1)


def test_markov_sequence_runs_and_composition():
    rng = np.random.default_rng(3)
    p_aa, p_bb = 0.57, 0.43
    seq = st.markov_sequence(300_000, p_aa, p_bb, rng)
    assert seq.mean() == pytest.approx(st.markov_composition(p_aa, p_bb), abs=0.005)
    runs = st.run_lengths(seq)
    assert runs.mean() == pytest.approx(1 / (1 - p_aa), rel=0.02)
    frac = runs[runs >= 5].sum() / runs.sum()
    assert frac == pytest.approx(st.unit_fraction_in_runs_at_least(5, p_aa), abs=0.01)


def test_element_mass_fraction():
    from rti.structure import element_mass_fraction, ATOMIC_MASS, formula_mass
    # ПТФЭ: 4F / C2F4
    assert abs(element_mass_fraction({"C2F4": 1.0}, "F") - 4 * ATOMIC_MASS["F"] / formula_mass("C2F4")) < 1e-12
    # нормировка долей и отсутствие элемента
    assert element_mass_fraction({"C2H4": 2.0}, "F") == 0.0
    w = element_mass_fraction({"C2H2F2": 1, "C3F6": 1}, "F")
    assert abs(w - 8 * ATOMIC_MASS["F"] / (formula_mass("C2H2F2") + formula_mass("C3F6"))) < 1e-12


def test_acid_number_stearic():
    # стеариновая кислота C18H36O2: 56,105·1000/284,48 = 197,2 мг KOH/г
    assert st.acid_number(st.formula_mass("C18H36O2")) == pytest.approx(197.2, abs=0.1)
    assert st.acid_number(146.14, 2) == pytest.approx(767.8, abs=0.2)  # адипиновая кислота


def test_formula_mass_flame_retardants():
    # справочные молярные массы: Sb2O3 291,5; гиббсит AlO3H3 78,0; B2O3 69,6
    assert st.formula_mass("Sb2O3") == pytest.approx(291.52, abs=0.01)
    assert st.formula_mass("AlO3H3") == pytest.approx(78.00, abs=0.01)
    assert st.formula_mass("B2O3") == pytest.approx(69.62, abs=0.01)
