import numpy as np
import pytest

from rti import fatigue as fa


def test_growth_rate_is_continuous_and_has_threshold():
    law = lambda T: fa.growth_rate(T, 1e-15, 2.5, T0=50, Tt=500)
    assert law(49.0) == 0
    assert law(500 * (1 - 1e-9)) == pytest.approx(float(law(500.0)), rel=1e-6)
    assert law(1000.0) == pytest.approx(1e-15 * 1000**2.5)


def test_cycles_match_closed_form():
    B, beta, q = 1e-15, 2.5, 2e7
    law = lambda T: fa.growth_rate(T, B, beta)
    N = fa.cycles(4e-5, 1e-3, q, law)
    assert N == pytest.approx(fa.power_cycles(4e-5, q, B, beta, 1e-3), rel=1e-4)
    assert fa.flaw_from_life(N, q, B, beta, 1e-3) == pytest.approx(4e-5, rel=1e-3)
    assert fa.cycles(4e-5, 1e-3, 1e6, lambda T: fa.growth_rate(T, B, beta, T0=50)) == np.inf


def test_miner_exact_for_power_law():
    law = lambda T: fa.growth_rate(T, 1e-15, 2.5)
    blocks = [(2e7, 5), (1e7, 50)]
    direct = fa.grow(4e-5, blocks, law, 1e-3)
    assert direct == pytest.approx(fa.miner_life(4e-5, blocks, law, 1e-3), rel=0.01)


def test_threshold_breaks_miner():
    """Слабые циклы под порогом Майнер не видит, а выросшая трещина — видит."""
    law = lambda T: fa.growth_rate(T, 1e-15, 2.5, T0=50)
    blocks = [(2e7, 50), (1e6, 5000)]                      # 1e6·40 мкм = 40 < 50 Дж/м²
    assert fa.grow(4e-5, blocks, law, 1e-3) < 0.99 * fa.miner_life(4e-5, blocks, law, 1e-3)
