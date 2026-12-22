import numpy as np
import pytest

from rti import swelling as sw
from rti import solutions as sl


def test_mixing_term_is_solution_theory():
    assert sw.mixing_term(0.3, 0.4) == pytest.approx(-sl.solvent_potential(0.3, 0.4, 1e15))


@pytest.mark.parametrize("phantom", [False, True])
def test_round_trip(phantom):
    a, b = sw.CHI_NR["толуол"]
    v = sw.equilibrium_fraction(150, 106.3, a, b, phantom=phantom)
    assert sw.network_density(v, a + b * v, 106.3, phantom=phantom) == pytest.approx(150)


def test_benzene_and_toluene_agree():
    nu = []
    for liq, Q, rho in (("бензол", 3.80, 0.879), ("толуол", 4.00, 0.867)):
        v = float(sw.rubber_fraction(Q, rho))
        a, b = sw.CHI_NR[liq]
        nu.append(float(sw.network_density(v, a + b * v, sw.V1_LIQ[liq])))
    assert nu[0] == pytest.approx(nu[1], rel=0.03)


def test_loose_network_power_law():
    v = [sw.equilibrium_fraction(n, 100, 0.3) for n in (0.01, 0.02)]
    assert np.log(v[1] / v[0]) / np.log(2) == pytest.approx(0.6, abs=0.01)


def test_kraus_detached_filler():
    """c = 0: наполнитель отслоился, каверна растёт вместе с каучуком и залита жидкостью."""
    v0, phi = 0.2, 0.2
    liquid = 1 / v0 - 1                       # на единицу объёма исходной резины
    vf = (1 - phi) / (1 - phi + liquid)
    assert sw.kraus_ratio(phi, v0, 0) == pytest.approx(v0 / vf)


def test_kraus_inverse():
    vf = 0.2 / sw.kraus_ratio(0.2, 0.2, 1.2)
    assert sw.gum_fraction(vf, 0.2, 1.2) == pytest.approx(0.2)


def test_pressure_zero_at_equilibrium():
    v = sw.equilibrium_fraction(150, 106.3, 0.39)
    assert abs(sw.swelling_pressure(v, 0.39, 106.3, 150)) < 1
    assert sw.swelling_pressure(0.8, 0.39, 106.3, 150) > 1e7


def test_diffusion_uptake():
    assert sw.diffusion_uptake(1e-3) == pytest.approx(4 * np.sqrt(1e-3 / np.pi), rel=1e-3)
    assert sw.diffusion_uptake(0.5) == pytest.approx(0.994, abs=1e-3)


def test_water_by_salt_osmotic_balance():
    G, T = 0.5e6, 373.15
    c = 1e6 / (sw.water_by_salt(G, T) * 58.44)
    assert 2 * c * sw.R * T == pytest.approx(2.5 * G)
