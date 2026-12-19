import numpy as np
import pytest

from rti import calendering as cal


def test_infinite_bank_leave_off_point():
    # классический результат Гаскелла: λ = 0,475, лист толще зазора в 1,226 раза
    lam = cal.newton_lambda(-np.inf)
    assert lam == pytest.approx(0.4751, abs=1e-4)
    assert 1 + lam**2 == pytest.approx(1.226, abs=1e-3)


def test_newton_pressure_properties():
    lam = cal.newton_lambda(-3.0)
    assert cal.newton_pressure(lam, lam) == pytest.approx(0.0, abs=1e-12)
    assert cal.newton_pressure(-3.0, lam) == pytest.approx(0.0, abs=1e-10)
    # в середине зазора давление ровно вдвое меньше максимального (Тадмор, разд. 10.5)
    assert cal.newton_pressure(0.0, lam) == pytest.approx(cal.newton_pressure(-lam, lam) / 2)
    # максимум — при ρ = −λ
    r = np.linspace(-3, lam, 20001)
    assert r[np.argmax(cal.newton_pressure(r, lam))] == pytest.approx(-lam, abs=1e-3)


def test_power_law_reduces_to_newton():
    # при n = 1 масштабы различаются ровно в 8 раз
    r2 = -2.5
    lam_n = cal.newton_lambda(r2)
    lam_p = cal.power_lambda(r2, 1.0)
    assert lam_p == pytest.approx(lam_n, abs=1e-8)
    assert 8 * cal.power_pressure(-lam_p, lam_p, 1.0) == pytest.approx(
        cal.newton_pressure(-lam_n, lam_n), rel=1e-6)
    assert 8 * cal.power_force(lam_p, r2, 1.0) == pytest.approx(cal.newton_force(lam_n, r2), rel=1e-6)


def test_outputs():
    assert cal.output_sheet(10, 1.0, 1e-3, 1000, a=1.0, K=1.0) == pytest.approx(600.0)
    assert cal.output_fabric(50) == pytest.approx(2700.0)
