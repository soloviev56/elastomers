import numpy as np
import pytest

from rti import reinforce as rf
from rti.fracture import edge_cut_k

LAM = np.linspace(1, 8, 200)
SIG = 0.4e6 * (LAM - LAM**-2)


def test_energy_density_matches_integral():
    exact = 0.4e6 * (LAM**2 / 2 + 1 / LAM - 1.5)
    assert rf.energy_density(LAM, SIG) == pytest.approx(exact, rel=1e-3, abs=50)


def test_grosch_inverse():
    U = rf.grosch_breaking_energy(0.4)
    assert U == pytest.approx(410 * (0.4 * U) ** (2 / 3))
    assert rf.grosch_loss_fraction(U) == pytest.approx(0.4)


def test_flaw_size_inverts_tearing_energy():
    c = rf.flaw_size(5e3, 8e6, 5.0)
    assert rf.tearing_energy(c, 8e6, 5.0) == pytest.approx(5e3)
    assert c == pytest.approx(5e3 / (2 * edge_cut_k(5.0) * 8e6))


def test_strength_drops_at_critical_cut():
    args = (LAM, SIG, 5e3, 20e3, 4.0)
    s = np.array([rf.strength_with_cut(c, *args)[0] for c in np.linspace(0.2e-3, 3e-3, 80)])
    assert np.all(np.diff(s) <= 1e-6)
    U = np.interp(4.0, LAM, rf.energy_density(LAM, SIG))
    critical = rf.flaw_size(5e3, U, 4.0)
    just_below, just_above = (rf.strength_with_cut(critical * q, *args)[0] for q in (0.98, 1.02))
    assert just_below > 1.5 * just_above


def test_onset_and_fraction():
    assert rf.onset_strain(0.0, 250) == 250
    assert rf.onset_strain(0.2, 250) == pytest.approx(250 / (1 + 0.5 + 0.564))
    assert rf.filler_fraction(50, 1.8) == pytest.approx((50 / 1.8) / (100 / 0.92 + 50 / 1.8))
