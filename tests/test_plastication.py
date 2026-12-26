import numpy as np
import pytest

from rti import plastication as pl


def test_cuts_and_mooney_are_inverse():
    cuts = pl.chain_cuts(80, 45)
    assert pl.mooney(80, 1 + cuts) == pytest.approx(45)
    assert pl.chain_cuts(80, 20) == pytest.approx(1.0)        # вчетверо жиже — вдвое короче
    assert pl.chain_cuts(80, 45, b=3.4) < cuts


def test_adiabatic_rise():
    assert pl.adiabatic_rise(0.3) == pytest.approx(0.3 * 3.6e6 / 1900)
    assert pl.adiabatic_rise(0.3, kept=0.1) == pytest.approx(56.8, abs=0.1)


def test_carrer():
    P, S, R = pl.carrer(10, 5, 7)
    assert P == pytest.approx(0.2) and P == pytest.approx(S * R)


def test_cold_start_without_work_only_relaxes_to_wall():
    t, T, x = pl.masticate(60, T_wall=323, T_start=373, power=0)
    assert T[-1] == pytest.approx(323, abs=0.1)
    assert np.all(np.diff(x) > 0)


def test_heat_balance_steady_state():
    t, T, x = pl.masticate(40, k=0.0)                         # масса не меняется
    from rti.mechano import shift_nr
    heat = 1500 * (shift_nr(T[-1]) / shift_nr(323)) ** 0.35
    assert heat == pytest.approx(10 * (T[-1] - 323), rel=1e-3)


def test_passes_continue_from_previous():
    r = pl.passes([12, 12])
    assert r[1][2][0] == pytest.approx(r[0][2][-1])
    assert r[1][1][0] == pytest.approx(323)
