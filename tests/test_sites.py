import numpy as np
import pytest

from rti import sites


def test_chlorine_share_roundtrip():
    x = sites.chlorinated_fraction(0.3)
    M = sites.CH2 + x * (sites.CL - 1.008)
    assert x * sites.CL / M == pytest.approx(0.3)
    assert sites.chlorinated_fraction(sites.CL / (sites.CH2 + sites.CL - 1.008)) == pytest.approx(1)


def test_long_runs_against_random_chain():
    rng = np.random.default_rng(1)
    x, L, n = 0.15, 12, 400_000
    cut = np.flatnonzero(np.r_[True, rng.random(n) < x, True])
    runs = np.diff(cut) - 1
    assert runs[runs >= L].sum() / runs.sum() == pytest.approx(sites.long_runs(x, L), abs=0.01)
    assert sites.long_runs(0.2, 1) == pytest.approx(1)


def test_groups_and_dose():
    assert sites.density(0.0128, sites.S) * sites.spacing(0.0128, sites.S) == pytest.approx(1e3)
    # два конца SH, один MnO2 на два SH
    assert sites.oxidant_dose(2500, 86.94) == pytest.approx(3.478, abs=1e-3)
    assert sites.monomer_shares([0.678, 0.322], [92.52, 44.05]).sum() == pytest.approx(1)


def test_mc():
    assert sites.modulus(1270, sites.mc_from_branches(166.3, 0.02)) / 1e6 == pytest.approx(0.568, abs=0.002)


def test_neutral_dose_and_clusters():
    # 7 % метакриловой кислоты — 0,813 моль/кг; половина моля ZnO на группу
    assert sites.neutral_dose(0.07, 86.09, 81.38) == pytest.approx(3.309, abs=2e-3)
    assert sites.neutral_dose(0.07, 86.09, 81.38, 1) == pytest.approx(6.617, abs=2e-3)
    d = sites.cluster_spacing(0.813, 50, 990)
    assert d == pytest.approx(4.69e-9, rel=0.01)
    assert sites.cluster_spacing(0.813, 400, 990) == pytest.approx(2 * d)   # 8 групп → вдвое дальше


def test_agent_crosslinks_against_random_draw():
    # до стехиометрии — все молекулы, на ней максимум, при двойном избытке — половина
    assert sites.agent_crosslinks(0.2, 0.05) == pytest.approx(0.05)
    assert sites.agent_crosslinks(0.2, 0.1) == pytest.approx(0.1)
    assert sites.agent_crosslinks(0.2, 0.2) == pytest.approx(0.05)
    assert sites.agent_crosslinks(0.2, 0.0) == 0
    # розыгрыш: 20 000 групп случайно выбирают концы 20 000 молекул
    ends = np.random.default_rng(1).permutation(40_000)[:20_000] // 2
    n = np.bincount(ends, minlength=20_000)
    assert (n == 2).mean() * 0.2 == pytest.approx(0.05, rel=0.05)
    assert (n == 1).mean() * 0.2 == pytest.approx(sites.dangling(0.2, 0.2), rel=0.05)
