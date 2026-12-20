import numpy as np
import pytest

from rti import peroxide as px


def test_two_point_arrhenius_roundtrip():
    E, lnA = px.arrhenius_from_half_lives(117.0, 600.0, 137.0, 60.0)
    assert px.half_life(117.0, E, lnA) == pytest.approx(600.0)
    assert px.half_life(137.0, E, lnA) == pytest.approx(60.0)
    assert px.temperature_for_half_life(60.0, E, lnA) == pytest.approx(137.0)
    assert 150e3 < E < 157e3          # дикумилпероксид: ≈153 кДж/моль


def test_decomposition_table():
    # Дик (2010), табл. 17.2: 1 → 50 %, 2 → 75 %, 10 → 99,9 %
    assert px.decomposed_fraction(1.0, 1.0) == pytest.approx(0.5)
    assert px.decomposed_fraction(2.0, 1.0) == pytest.approx(0.75)
    assert px.decomposed_fraction(10.0, 1.0) == pytest.approx(0.999, abs=1e-3)
    assert px.half_lives_to(0.9) == pytest.approx(np.log2(10))


def test_crosslink_density():
    # 2 м.ч. ДКП (270,37 г/моль), f = 1: 7,40e-5 моль/г
    assert px.crosslinks(2.0, 270.37, 1.0) == pytest.approx(7.397e-5, rel=1e-3)
    assert px.chain_density(2.0, 270.37, 1.0, 920.0) == pytest.approx(136.1, rel=1e-3)
