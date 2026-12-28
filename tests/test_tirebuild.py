import numpy as np
import pytest
from rti import tirebuild as tb


def test_pantograph():
    assert tb.cord_angle(54, 1.0) == pytest.approx(54)
    assert tb.lock_stretch(60) == pytest.approx(2)
    assert np.isnan(tb.cord_angle(60, 2.01))
    assert tb.gap_strain(1.5, 1.0, 0.5) == pytest.approx(2)


def test_profile_radial():
    """Кривизна у короны — из профиля; натяжение согласовано с осевым равновесием."""
    rc, rw, rb = 0.30, 0.24, 0.19
    r, z = tb.carcass_profile(rc, rw, rb)
    i = 60                                              # z² ≈ 2R(r_c − r)
    assert z[i] ** 2 / (2 * (rc - r[i])) == pytest.approx(tb.crown_radius(rc, rw), rel=0.01)
    assert r[np.argmax(z)] == pytest.approx(rw, abs=2e-4)


def test_profile_meets_laplace():
    """p = N_φ κ_φ + N_θ sin φ / r для диагонального каркаса — независимая проверка формулы sin φ."""
    rc, rw, bc = 0.30, 0.24, np.radians(35)
    r = np.linspace(0.2, 0.295, 2001)
    sb = np.sqrt(1 - (r * np.cos(bc) / rc) ** 2)
    sphi = (r**2 - rw**2) * sb / ((rc**2 - rw**2) * np.sin(bc))
    N = (r**2 - rw**2) / (2 * r * np.where(sphi == 0, np.nan, sphi))   # осевое равновесие, p = 1
    Nt = N * (1 - sb**2) / sb**2
    p = N * np.gradient(sphi, r) + Nt * sphi / r
    assert np.nanmax(np.abs(p[5:-5] - 1)) < 1e-3


def test_belt_and_bead():
    assert tb.belt_force(2e5, 0.3, 0.1) == pytest.approx(6000)
    assert tb.bead_force(2e5, 0.3, 0.24, 0.24) == pytest.approx(2e5 * (0.3**2 - 0.24**2) / 2)


def test_tra_matches_table():
    """295/75R22,5: отношение нагрузок при 120 и 100 psi и порядок величины."""
    assert (120 / 100) ** 0.7 == pytest.approx(6610 / 5780, rel=0.01)
    assert tb.tra_load(1, 689.5, 295, 571.5) == pytest.approx(5780 * 0.4536, rel=0.03)


def test_wall_cure_uniform():
    """Тонкая стенка при T_ref: эквивалентное время равно настоящему."""
    f = lambda t: 155.0
    d = tb.wall_cure(2e-3, 600, f, f, T0=155.0)
    assert d["press"] == pytest.approx(10, rel=1e-6)
    d = tb.wall_cure(20e-3, 600, f, f, after=600)
    assert (d["total"] > d["press"]).all() and d["press"][30] < 10
