import numpy as np
import pytest

from rti import latex as lx


def test_debye_length():
    assert lx.debye(100) * 1e9 == pytest.approx(0.96, abs=0.01)      # 0,304/√c нм
    assert lx.debye(100, 2) == pytest.approx(lx.debye(100) / 2)


def test_ccc_is_tangent_point():
    # на пороге максимум энергии равен нулю
    for z in (1, 2):
        c = lx.ccc(0.03, z)
        h = np.linspace(0.3, 3, 20001) * lx.debye(c, z)
        assert np.max(lx.dlvo(h, 5e-7, 0.03, c, z)) == pytest.approx(0, abs=1e-3)
        assert lx.barrier(5e-7, 0.03, 0.7 * c, z) > 0 == lx.barrier(5e-7, 0.03, 1.3 * c, z)


def test_soap_and_count():
    d = 1e-7
    n = lx.particles_per_gram(1.0, d)
    molecules = n * np.pi * d**2 / 0.35e-18
    assert lx.soap_demand(d) == pytest.approx(100 * molecules / 6.02214e23 * 320.6, rel=1e-4)


def test_centrifuge():
    d = lx.cut_diameter(5e-4, 20, 7e4, phi=0.3)
    assert lx.stokes(d, 7e4, phi=0.3) * 20 == pytest.approx(5e-4)
    assert lx.recovered(d / 2, d) == pytest.approx(0.25) and lx.recovered(2 * d, d) == 1


def test_viscosity_and_gel():
    assert lx.krieger(0.01, 0.7) / 1e-3 == pytest.approx(1.025, abs=1e-3)     # предел Эйнштейна
    assert lx.gel_thickness(4, 1e-9, 2) == pytest.approx(2 * lx.gel_thickness(1, 1e-9, 2))
    assert lx.gel_thickness(1e9, 1e-9, 2, 5e-4) == 5e-4
    assert lx.drying_time(2e-3, 700, 1e-14, 3e4) == pytest.approx(4 * lx.drying_time(1e-3, 700, 1e-14, 3e4))
