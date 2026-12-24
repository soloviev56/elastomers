import numpy as np
import pytest
from scipy.constants import N_A

from rti import ssbr


def test_fox_limits_are_homopolymers():
    """Чистые компоненты: 1,4-ПБ около −100 °C, 1,2-ПБ около 0 °C, полистирол около 100 °C."""
    assert ssbr.tg_fox(0, 0) == pytest.approx(-100, abs=1)
    assert ssbr.tg_fox(0, 1) == pytest.approx(0, abs=1)
    assert ssbr.tg_fox(1, 0) == pytest.approx(100, abs=1)
    assert ssbr.tg_fox(1, 0.7) == pytest.approx(ssbr.tg_fox(1, 0))


def test_tabulated_values():
    """Табл. 2.5 у Купермана: расчёт по обеим формулам."""
    S, V = np.array([23.5, 25, 33, 15]) / 100, np.array([12, 15, 16, 57]) / 100
    assert ssbr.tg_linear(S, V) == pytest.approx([-56, -51, -37, -21.3], abs=1.0)
    assert ssbr.tg_fox(S, V) == pytest.approx([-68, -63, -52, -40], abs=1.6)


def test_vinyl_inverse():
    assert ssbr.tg_fox(0.25, ssbr.vinyl_for_tg(-30, 0.25)) == pytest.approx(-30)
    assert ssbr.vinyl_in_polymer(0.25, 0.6) == pytest.approx(0.45)


def test_blocky_styrene():
    # идеальная азеотропная сополимеризация r = 1: статистика Бернулли
    p = 0.15
    assert ssbr.blocky_styrene(1 - p, 1, 1, 3) == pytest.approx(p**2 * (3 - 2 * p), rel=1e-3)
    assert ssbr.blocky_styrene(0.85, 26, 0.04, 6) > 0.4 > 1e-2 > ssbr.blocky_styrene(0.85, 0.88, 0.51, 6)


def test_group_density():
    # 1 моль групп на 1 нм²·N_A поверхности
    assert ssbr.groups_per_nm2(100, 100, 1, 1, N_A / 1e18) == pytest.approx(1)
