import numpy as np
import pytest

from rti import sealing as sl


def test_set_and_error():
    assert sl.compression_set(6.3, 4.725, 5.67) == pytest.approx(0.4)
    d = sl.compression_set(6.3, 4.725, 5.65) - sl.compression_set(6.3, 4.725, 5.67)
    assert d == pytest.approx(sl.set_error(6.3, 0.25, 0.02))


def test_physical_set_against_superposition():
    """Прямое решение уравнения Больцмана: сжатие на t_hold, затем σ = 0."""
    s, th = 0.03, 1e4
    E = lambda t: 1 - s * np.log10(1 + t / 1e-3)
    tr = np.concatenate([[0], np.logspace(-3, 4, 400)])
    # ступени деформации d[j] при tr[j] после разгрузки
    d = np.zeros(tr.size)
    for i in range(tr.size):
        carry = E(th + tr[i]) + sum(d[j] * E(tr[i] - tr[j]) for j in range(i))
        d[i] = -carry / E(0)
    eps = 1 + np.cumsum(d)
    for t in (10.0, 100.0, 1000.0):
        num = np.interp(np.log(t), np.log(tr[1:]), eps[1:])
        est = sl.physical_set(th, t, s)
        assert est < num < 1.6 * est


def test_two_networks():
    assert sl.two_network_set(0.5, 1e-3) == pytest.approx(0.5, abs=1e-3)
    assert sl.two_network_set(0.5, 0.25) == pytest.approx(0.57, abs=0.005)
    assert sl.two_network_set(0.5, 0.25, 0.5) == pytest.approx(0.40, abs=0.005)
    assert sl.two_network_set(1.0, 0.25) == 0


def test_max_set():
    assert sl.max_set(0.25, 0.02) == pytest.approx(0.92)
    h0, e, op = 10, 0.25, 0.02
    free = h0 - sl.max_set(e, op) * h0 * e
    assert free == pytest.approx(h0 * (1 - e + op))


def test_time_and_energy():
    terms = [(1.0, 10.0)]
    assert sl.time_to_ratio(0.5, terms) == pytest.approx(10 * np.log(2))
    T = [75, 100, 125]
    times = [sl.shift(90e3, 125, t) for t in T]
    assert sl.activation_energy(T, times) == pytest.approx(90e3)
