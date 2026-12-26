import numpy as np
import pytest
from rti import viscometry as vm

K, N = 1.7e5, 0.13


def test_bagley_recovers_stress():
    x = np.array([5, 10, 20.0])
    tau, e = vm.bagley(x, 4 * 0.3e6 * (x + 2.5))
    assert tau == pytest.approx(0.3e6) and e == pytest.approx(2.5)


def test_rabinowitsch_power_law():
    tau = np.linspace(0.2e6, 0.4e6, 9)
    g, n = vm.rabinowitsch(vm.capillary_rate(tau, 1e-3, K, N), tau)
    assert n == pytest.approx(np.full(9, N)) and K * g**N == pytest.approx(tau)


def test_slip():
    R = np.array([0.5, 1, 1.5]) * 1e-3
    v, g0 = vm.slip(R, vm.capillary_rate(0.3e6, R, K, N, 2e-3))
    assert v == pytest.approx(2e-3) and g0 == pytest.approx(vm.capillary_rate(0.3e6, 1, K, N))


def test_disc_rim_stress_matches_faces():
    R = vm.ROTOR["L"] / 2
    one_side = vm.mooney_torque(K, N)[0] / 2
    assert vm.disc_rim_stress(one_side, R, N) == pytest.approx(K * vm.mooney_rim_rate() ** N)


def test_mooney_against_capillary():
    # Kleinschmidt et al. 2023: измерено 85 и 76 ед.
    assert vm.mooney_units(170912, 0.13) == pytest.approx(85, rel=0.1)
    assert vm.mooney_units(149267.56, 0.14) == pytest.approx(76, rel=0.1)
    assert vm.mooney_rim_rate() == pytest.approx(1.58, abs=0.01)


def test_couette_newtonian():
    # ньютоновская жидкость: M = 4πμLΩ/(1/R² − 1/Rc²)
    R, Rc, om = vm.ROTOR["L"] / 2, vm.CAVITY_D / 2, 2 * np.pi * 2 / 60
    assert vm.mooney_torque(1.0, 1.0)[1] == pytest.approx(4 * np.pi * vm.ROTOR_T * om / (R**-2 - Rc**-2))
