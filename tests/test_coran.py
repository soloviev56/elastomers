from pathlib import Path

import numpy as np
import pytest

from rti import coran

BASE = Path(__file__).resolve().parents[1] / "data" / "cure"


def test_fit_karkas_145_good():
    d = np.loadtxt(BASE / "karkas_145.csv", skiprows=1)
    res = coran.fit_coran(d[:, 0], d[:, 1])
    assert res["rmse"] < 0.05
    assert 0.0 <= res["t_ind"] <= d[:, 0].max()
    assert res["k1"] > 0


def test_coran_bounds_and_monotone_before_reversion():
    t = np.linspace(0, 30, 300)
    a = coran.coran_cure(t, t_ind=2.0, k1=1.0, k2=0.0)
    assert a.min() >= 0.0 and a.max() <= 1.0
    assert np.all(np.diff(a) >= -1e-12)


def test_fit_series_expdata_minutes():
    raw = np.genfromtxt(BASE / "exp_data.csv", delimiter="\t", skip_header=1)
    # серия B-0-170 (столбцы 10, 11)
    res = coran.fit_coran(raw[:, 10], raw[:, 11])
    assert res["rmse"] < 0.06


def test_rate_increases_with_temperature():
    raw = np.genfromtxt(BASE / "exp_data.csv", delimiter="\t", skip_header=1)
    r143 = coran.fit_coran(raw[:, 0], raw[:, 1])   # Y-05-143
    r170 = coran.fit_coran(raw[:, 4], raw[:, 5])   # Y-05-170
    assert r170["k1"] > r143["k1"]


def test_arrhenius_increases_with_temperature():
    assert coran.k1_arrhenius(170.0, 1e5, 50000) > coran.k1_arrhenius(140.0, 1e5, 50000)


def test_classical_coran_without_reversion():
    t = np.linspace(0, 30, 300)
    a = coran.coran_cure_classical(t, t_ind=1.0, k=0.5)
    assert np.all(np.diff(a) >= -1e-12)     # без спада
    assert a.max() <= 1.0


def test_reversion_required_at_170c():
    # при 170 °C кривая падает после максимума: классический Корран не описывает,
    # модифицированный (k2>0) — описывает
    raw = np.genfromtxt(BASE / "exp_data.csv", delimiter="\t", skip_header=1)
    for ci in (4, 10):        # Y-05-170, B-0-170
        t, M = raw[:, ci], raw[:, ci + 1]
        rc = coran.fit_coran(t, M, reversion=False)
        rm = coran.fit_coran(t, M, reversion=True)
        assert rm["k2"] > 0
        assert rm["rmse"] < rc["rmse"]


def test_calibration_temperature_trends():
    cal = coran.CALIBRATED["B-0"]
    k1_lo, _, ti_lo = coran.params_at_T(143.0, cal)
    k1_hi, _, ti_hi = coran.params_at_T(170.0, cal)
    assert k1_hi > k1_lo          # скорость растёт с T
    assert ti_hi < ti_lo          # индукция сокращается с T


def test_profile_matches_isothermal_constant_T():
    t = np.arange(0, 30.0 + 1e-9, 0.05)
    cal = coran.CALIBRATED["Y-05"]
    a_iso = coran.simulate_isothermal(t, 155.0, cal)
    a_pro = coran.simulate_profile(t, np.full_like(t, 155.0), cal)
    assert np.max(np.abs(a_iso - a_pro)) < 0.03


def test_t90_decreases_with_temperature():
    t = np.arange(0, 40.0 + 1e-9, 0.05)
    cal = coran.CALIBRATED["B-0"]
    t90_143 = coran.time_to_alpha(t, coran.simulate_isothermal(t, 143.0, cal), 0.9)
    t90_170 = coran.time_to_alpha(t, coran.simulate_isothermal(t, 170.0, cal), 0.9)
    assert t90_170 < t90_143


def test_reversion_in_calibrated_isotherm_170():
    t = np.arange(0, 30.0 + 1e-9, 0.05)
    a = coran.simulate_isothermal(t, 170.0, coran.CALIBRATED["B-0"])
    assert a[-1] < a.max() - 0.2   # выраженный спад после пика


def test_coupled_slab_heats_and_spatial_gradient():
    t = np.linspace(0, 60, 241)
    r = coran.coupled_slab(t, 0.025, coran.CALIBRATED["B-0"], a=1e-7,
                           T_mold_c=150, T_init_c=20, n_nodes=21, dH=0.0)
    c = r["T"].shape[1] // 2
    assert r["T"][-1, c] > 148.0                 # центр прогрелся
    a_center_10 = float(np.interp(10, r["t"], r["alpha"][:, c]))
    a_surf_10 = float(np.interp(10, r["t"], r["alpha"][:, 0]))
    assert a_surf_10 >= a_center_10 + 0.1        # поверхность вулканизуется раньше


def test_coupled_slab_exotherm_heats_center():
    t = np.linspace(0, 60, 241)
    r = coran.coupled_slab(t, 0.025, coran.CALIBRATED["B-0"], a=1e-7,
                           T_mold_c=150, T_init_c=20, n_nodes=21,
                           cp=1900, dH=30000.0)
    c = r["T"].shape[1] // 2
    assert r["T"][:, c].max() > 150.5


def test_coupled_slab_min_nodes():
    with pytest.raises(ValueError):
        coran.coupled_slab(np.linspace(0, 10, 50), 0.02, coran.CALIBRATED["B-0"],
                           n_nodes=2)


def test_coupled_cylinder_heats_and_gradient():
    t = np.linspace(0, 60, 241)
    r = coran.coupled_cylinder(t, 0.012, coran.CALIBRATED["B-0"], a=1e-7,
                              T_surface_c=150, T_init_c=20, n_nodes=17, dH=0.0)
    assert r["T"][-1, 0] > 148.0                     # центр прогрелся
    a_center_10 = float(np.interp(10, r["t"], r["alpha"][:, 0]))
    a_surf_10 = float(np.interp(10, r["t"], r["alpha"][:, -1]))
    assert a_surf_10 >= a_center_10 + 0.1


def test_coupled_cylinder_exotherm():
    t = np.linspace(0, 60, 241)
    r = coran.coupled_cylinder(t, 0.012, coran.CALIBRATED["B-0"], a=1e-7,
                              T_surface_c=150, T_init_c=20, n_nodes=17,
                              cp=1900, dH=30000)
    assert r["T"][:, 0].max() > 150.5


def test_coupled_cylinder_min_nodes():
    with pytest.raises(ValueError):
        coran.coupled_cylinder(np.linspace(0, 10, 50), 0.02,
                               coran.CALIBRATED["B-0"], n_nodes=2)
