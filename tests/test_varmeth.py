import numpy as np
import pytest

from rti import layers as la
from rti import varmeth as vm


@pytest.mark.parametrize("Phi", [0.25, 0.5, 1.0, 2.0])
def test_bounds_bracket_reference(Phi):
    ref = la.solve_flat("disk", Phi, nz=10, nr=40)[0]
    assert vm.stress_bound(Phi, 5, 2) < ref < vm.ritz2d(Phi, 5, 5)
    assert vm.ritz2d(Phi, 5, 5) < vm.ritz2d(Phi, 2, 2) < vm.ritz2d(Phi, 0, 0)


def test_cubic_is_one_term_ritz_and_one_hermite_element():
    for q in (0.3, 1, 4):
        assert vm.ritz2d(q, 0, 0) == pytest.approx(vm.cubic(q))
        assert vm.hermite(q, 1) == pytest.approx(vm.cubic(q))


def test_kantorovich_is_limit_of_series_and_elements():
    for q in (0.2, 1, 3):
        assert vm.book_ritz(q, 3000) == pytest.approx(vm.kantorovich(q), rel=1e-3)
        assert vm.hermite(q, 32) == pytest.approx(vm.kantorovich(q), rel=1e-4)
        assert vm.kantorovich(q) < vm.cubic(q) < vm.book_ritz(q, 1)


def test_strip():
    assert vm.kantorovich(8.0, "strip") == pytest.approx(4.8 + 4 * 64, rel=1e-3)
    assert vm.kantorovich(1.0, "strip") > la.solve_flat("strip", 1)[0]


def test_locking_grows_with_bulk_modulus():
    a, b = vm.penalty(1, 1e3)[0], vm.penalty(1, 1e5)[0]
    assert b > 50 * a
    assert vm.mixed(1) == pytest.approx(la.solve_flat("disk", 1)[0], rel=0.03)
