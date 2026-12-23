import numpy as np
import pytest

from rti import diffusion as df
from rti.swelling import diffusion_uptake


def test_membrane():
    # до начала ничего не прошло; потом — прямая с отсечкой l²/6D
    assert df.permeated(1e-3) == pytest.approx(0, abs=1e-6)
    assert df.permeated(2.0) == pytest.approx(2 - 1 / 6, abs=1e-6)
    assert df.time_lag(2, 0.5) == pytest.approx(4 / 3)


def test_layers_and_platelets():
    assert df.layers([1, 3], [2, 2]) == pytest.approx(2)
    assert df.layers([1, 1], [1, 1e9]) == pytest.approx(2)
    assert df.platelets(0, 50) == 1
    assert df.platelets(0.1, 100) == pytest.approx(0.15)


def test_bloom_and_couple():
    # масса, ушедшая через границу пары, вдвое меньше, чем при поддержании нуля
    x = np.linspace(0, 40, 40001)
    c = df.couple(x, 4.0, 1.0)
    assert np.trapezoid(c, x) == pytest.approx(df.bloom_mass(4.0, 1.0, 1.0) / 2, rel=1e-5)
    # максимум скорости: перебор по температуре
    T = np.linspace(250, 400, 150001)
    R, E, H = 8.314, 70e3, 20e3
    cs = np.exp(-H / R * (1 / T - 1 / 330))
    rate = np.where(cs < 1, (1 - cs) * np.exp(-E / 2 / R / T), 0)
    assert cs[rate.argmax()] == pytest.approx(df.fastest_bloom_ratio(E, H), rel=1e-3)


def test_uptake():
    fo = np.array([0, 0.01, 0.05, 0.2])
    assert df.uptake(fo) == pytest.approx(diffusion_uptake(fo), abs=2e-3)
    assert df.uptake(fo, desorption=True) == pytest.approx(df.uptake(fo), abs=1e-4)
    # √t сохраняется и при D(c); набухание быстрее высыхания
    up = df.uptake(np.array([0, 0.0025, 0.01]), a=2.0)
    assert up[2] / up[1] == pytest.approx(2, rel=0.02)
    assert up[2] > 1.1 * df.uptake(np.array([0, 0.0025, 0.01]), a=2.0, desorption=True)[2]
