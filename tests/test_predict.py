import numpy as np
import pytest

from rti import predict as pr


def test_tire_pulse_coefficients():
    c = pr.pulse_harmonics(1 / 3, 3)
    assert c[0] == pytest.approx(2 / (3 * np.pi), rel=1e-4)
    assert c[1] == pytest.approx(np.hypot(.6, 1.0392) / np.pi, rel=1e-3)
    assert c[3] == pytest.approx(4 / 9 / np.pi, rel=1e-3)


def test_pulse_loss():
    # полный размах с плавным ходом: 1 − cos — одна гармоника, у полусинуса их больше
    assert pr.pulse_loss(0.5) == pytest.approx(1.405, abs=.002)
    v = [pr.pulse_loss(d) for d in (.5, 1 / 3, .2, .1)]
    assert max(v) / min(v) < 1.11
    assert pr.pulse_loss(1 / 3, lambda n: n**0.2) > pr.pulse_loss(1 / 3)


def test_ranking_reversal():
    s = pr.crossover(17, 5.25, 9.5, 6.6)
    assert pr.fatigue_life(s, 17, 5.25) == pytest.approx(pr.fatigue_life(s, 9.5, 6.6))
    lab = pr.fatigue_life(3, 17, 5.25) / pr.fatigue_life(3, 9.5, 6.6)
    use = pr.fatigue_life(.5, 17, 5.25) / pr.fatigue_life(.5, 9.5, 6.6)
    assert pr.transfer_ratio(lab, 6, 5.25, 6.6) == pytest.approx(use)
    assert use < 1 < lab


def test_extrapolation_factor_monte_carlo():
    rng = np.random.default_rng(1)
    y1, y2 = rng.normal(0, 1, (2, 200000))
    x1, x2, x = 0.0, 1.0, 3.0
    y = y2 + (y2 - y1) * (x - x2) / (x2 - x1)
    assert y.std() == pytest.approx(pr.extrapolation_factor(x1, x2, x), rel=.01)
    assert pr.extrapolation_factor(0, 1, 1) == 1
