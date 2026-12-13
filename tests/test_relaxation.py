import numpy as np
import pytest

from rti import relaxation as rx


def test_wlf_zero_and_sign():
    assert rx.wlf_log_aT(0.0) == 0
    assert rx.wlf_log_aT(10.0) < 0 < rx.wlf_log_aT(-10.0)


def test_wlf_tadmor_example():
    # Тадмор и Гогос: ПВХ, T_g = 87 °C, 160 °C → lg a_T = −10,2
    assert rx.wlf_log_aT(73.0) == pytest.approx(-10.2, abs=0.05)


def test_wlf_domain():
    with pytest.raises(ValueError):
        rx.wlf_log_aT(-60.0)


@pytest.mark.parametrize("n", [1, 2, 5])
def test_decades_inverse(n):
    x = rx.wlf_dT_for_decades(n)
    assert rx.wlf_log_aT(x) == pytest.approx(-n)


def test_kargin_slonimsky_inverse():
    B, C = 6.68, 263.0
    x = rx.kargin_slonimsky_dT(1.9, B, C)
    assert B * x / (C + x) == pytest.approx(1.9)
    with pytest.raises(ValueError):
        rx.kargin_slonimsky_dT(7.0, B, C)
