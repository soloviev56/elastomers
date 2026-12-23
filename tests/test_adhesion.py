import numpy as np
import pytest

from rti import adhesion as ad

PDMS, PE, PIB = (19.2, 1.3), (32.8, 1.4), (33.6, 0.0)


def test_work_of_cohesion():
    for f in (ad.adhesion_work, ad.adhesion_work_wu):
        assert f(PE, PE) == pytest.approx(2 * sum(PE))
        assert ad.interfacial_tension(PE, PE, f) == pytest.approx(0)


def test_wu_reproduces_published_table():
    """Einsla et al. (2023), табл. 1: ПИБ — ПЭ 66,4; ПЭ — ПДМС 51,1; ПИБ — ПДМС 48,9."""
    assert ad.adhesion_work_wu(PIB, PE) == pytest.approx(66.4, abs=0.1)
    assert ad.adhesion_work_wu(PE, PDMS) == pytest.approx(51.1, abs=0.1)
    assert ad.adhesion_work_wu(PIB, PDMS) == pytest.approx(48.9, abs=0.1)


def test_angles_round_trip():
    a = ad.contact_angle(PE, ad.WATER), ad.contact_angle(PE, ad.DIIODOMETHANE)
    assert ad.solid_components(a[0], ad.WATER, a[1], ad.DIIODOMETHANE) == pytest.approx(PE)


def test_medium_reduces_to_vacuum():
    assert ad.adhesion_work_in_medium(PE, PIB, (0, 0)) == pytest.approx(ad.adhesion_work(PE, PIB))


def test_jkr_limits():
    R, K, W = 0.01, 4e6, 0.07
    assert ad.jkr_radius(1.0, R, K, 0) == pytest.approx((R / K)**(1/3))      # Герц
    a0 = ad.jkr_radius(0, R, K, W)
    assert a0**3 == pytest.approx(6 * np.pi * W * R**2 / K)
    a1 = ad.jkr_radius(-ad.jkr_pulloff(R, W) * (1 - 1e-12), R, K, W)
    assert a1 / a0 == pytest.approx(0.25**(1/3), rel=1e-3)                  # отрыв скачком
    with pytest.raises(ValueError):
        ad.jkr_radius(-1.01 * ad.jkr_pulloff(R, W), R, K, W)


def test_peel():
    assert ad.peel_force(1000, 180) == pytest.approx(500)
    f = ad.peel_force(1000, 30, 5e6, 1e-3)
    assert ad.peel_energy(f, 30, 5e6, 1e-3) == pytest.approx(1000)
    assert ad.peel_force(10, 0, 5e6, 1e-3) == pytest.approx(np.sqrt(2 * 10 * 5e3))
    assert ad.peel_force(1000, 90, 1e12, 1) == pytest.approx(1000)


def test_shear_lag():
    assert ad.lap_shear_concentration(1e-6, 1e6, 1e-3, 1e11, 1e-3) == pytest.approx(1)
    short = ad.pullout_force(1e-5, 5e6, 5e-4, 5e-3, 2e6, 2e11)
    assert short == pytest.approx(2 * np.pi * 5e-4 * 5e6 * 1e-5, rel=1e-3)


def test_rate():
    v = ad.rate_for_energy(100, 1, 1e-6, 0.5)
    assert 1 + (v / 1e-6)**0.5 == pytest.approx(100)
    assert ad.rate_for_energy(0.5, 1, 1e-6, 0.5) == 0
