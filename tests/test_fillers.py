import numpy as np
import pytest

from rti import fillers


def test_sphere_diameter_roundtrip():
    d = fillers.sphere_diameter(75.0, 1.8)
    assert abs(d - 44.44) < 0.01
    assert abs(fillers.sphere_surface(d, 1.8) - 75.0) < 1e-9


def test_sphere_surface_direct():
    # 1 г сфер диаметром 100 нм: N = m/(ρ·πd³/6), S = N·πd² = 6/(ρd)
    rho, d_nm = 2.0, 100.0
    d = d_nm * 1e-9
    m = 1e-3                                  # кг
    n = m / (rho * 1e3 * np.pi * d**3 / 6)
    S = n * np.pi * d**2                      # м² на 1 г
    assert abs(S - fillers.sphere_surface(d_nm, rho)) < 1e-9


def test_lognormal_ratio_matches_sampling():
    rng = np.random.default_rng(1)
    sg = 1.5
    d = rng.lognormal(0.0, np.log(sg), 2_000_000)
    d32 = (d**3).mean() / (d**2).mean()
    assert abs(d32 / d.mean() - fillers.d32_over_d10(sg)) < 0.01
    assert fillers.d32_over_d10(1.0) == 1.0


def test_plate_thickness_and_groups():
    from rti import fillers as fl
    # пластинка толщиной 50 нм из материала 2,0 г/см³: S = 2/(ρt) = 20 м²/г
    assert fl.plate_thickness(20.0, 2.0) == pytest.approx(50.0)
    # 1 группа/нм² на 100 м²/г: 1e20 групп/г = 0,166 ммоль/г
    assert fl.surface_group_content(1.0, 100.0) == pytest.approx(0.16605, rel=1e-4)
