import numpy as np
import pytest

from rti import probes as p


def test_nmr_round_trip():
    for s, v in ((23.5, 20.7), (25, 57), (0, 10), (40, 0)):
        assert p.sbr_from_nmr(*p.sbr_nmr_areas(s, v)) == pytest.approx((s, v))
    # формула винила V = 2C/(C + 2D)
    _, d, c = p.sbr_nmr_areas(0, 30)
    assert 100 * 2 * c / (c + 2 * d) == pytest.approx(30)


def test_bragg_scherrer():
    assert p.two_theta(10.0, 0.154) == pytest.approx(2 * 26.5 / 60, rel=0.01)   # пример Тагер, с. 65
    assert p.d_orthorhombic((2, 0, 0), (1.246, 0.889, 0.81)) == pytest.approx(0.623)
    assert p.scherrer(np.degrees(0.9 * 0.154 / 10), 0, 0.154) == pytest.approx(10)
    assert p.crystal_density((1.246, 0.889, 0.810), 8, 68.12, 92) == pytest.approx(1.0, abs=0.012)


def test_debye():
    q = np.linspace(1e-3, 0.05, 40)
    assert p.guinier_radius(q, p.debye(q, 3.3)) == pytest.approx(3.3, rel=0.01)
    assert p.debye(50.0, 3.3) == pytest.approx(2 / (50 * 3.3)**2, rel=0.01)
    assert p.debye([0.0, 0.01], 1.0)[0] == 1


def test_neutron_contrast():
    # лёгкая и тяжёлая вода: −0,56 и 6,4 (10⁻⁶ Å⁻²)
    assert p.scattering_length_density({"H": 2, "O": 1}, 0.997) == pytest.approx(-0.56, abs=0.01)
    assert p.scattering_length_density({"D": 2, "O": 1}, 1.105) == pytest.approx(6.4, abs=0.05)


def test_sections():
    rng = np.random.default_rng(3)
    for t in (0.0, 1.0, 5.0):
        assert p.section_radii(1.0, t, 200_000, rng).mean() == pytest.approx(p.section_mean_ratio(t), abs=0.003)
    assert p.section_mean_ratio(0) == pytest.approx(np.pi / 4)
