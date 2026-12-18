import numpy as np
import pytest

from rti import mixing as mx


def test_mill_volume_and_output():
    # См 2100 660/660: c·D·L при c = 0,0065…0,0085
    assert mx.mill_batch_volume(66, 210, 0.0065) == pytest.approx(90.09)
    # G = 60·V·ρ·α/t: 100 дм³, 1,1 кг/дм³, α = 0,85, 30 мин → 187 кг/ч
    assert mx.batch_output(100, 1.1, 30, alpha=0.85) == pytest.approx(187.0)


def test_mixer_output_matches_dik_table():
    # 216 кг за 3 мин — 4320 кг/ч при α = 1 (Дик, табл. 23.2)
    assert mx.batch_output(216, 1.0, 3.0, alpha=1.0) == pytest.approx(4320)


def test_striation_thickness():
    assert mx.striation_thickness(1.0, 0.0) == pytest.approx(1.0)
    r = mx.striation_thickness(1.0, np.array([10.0, 1000.0]))
    assert r[1] == pytest.approx(1e-3, rel=1e-6)
    assert np.all(np.diff(r) < 0)


def test_temperature_rise():
    # 1 МДж/м³ в воде (1000 кг/м³, 4184 Дж/(кг·К)) — 0,239 К
    assert mx.temperature_rise(1e6, 1000, 4184) == pytest.approx(0.239, rel=1e-3)
    assert mx.temperature_rise(1e6, 1000, 4184, 0.5) == pytest.approx(0.1195, rel=1e-3)


def test_loose_volume():
    assert mx.loose_volume({"a": (10, 0.5), "b": (2, 2.0)}) == pytest.approx(21.0)
