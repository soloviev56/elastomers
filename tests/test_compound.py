import pytest

from rti import compound as cp

# Модельная смесь I (Дик, 2010, табл. 4.1): плотность 1,125, объём 154,22
DIK_I = {
    "SBR 1500": (100.0, 0.94), "N660": (50.0, 1.80), "масло": (15.0, 1.00),
    "ZnO": (3.0, 5.57), "стеариновая кислота": (2.0, 0.85), "СА-Т": (1.5, 1.28),
    "сера": (2.0, 2.00),
}


def test_dik_model_compound():
    assert cp.total_phr(DIK_I) == pytest.approx(173.5)
    assert sum(cp.volumes(DIK_I).values()) == pytest.approx(154.22, abs=0.01)
    assert cp.density(DIK_I) == pytest.approx(1.125, abs=5e-4)


def test_fractions_sum_to_one():
    assert sum(cp.mass_fractions(DIK_I).values()) == pytest.approx(1.0)
    assert sum(cp.volume_fractions(DIK_I).values()) == pytest.approx(1.0)


def test_pure_rubber():
    r = {"каучук": (100.0, 0.92)}
    assert cp.density(r) == pytest.approx(0.92)
    assert cp.volume_fractions(r)["каучук"] == pytest.approx(1.0)


# Цены Дика (2010, табл. 4.1), $/фунт
DIK_PRICES = {"SBR 1500": 0.72, "N660": 0.3275, "масло": 0.0838, "ZnO": 0.60,
              "стеариновая кислота": 0.51, "СА-Т": 3.29, "сера": 0.159}


def test_dik_prices():
    assert cp.price_per_mass(DIK_I, DIK_PRICES) == pytest.approx(0.563, abs=5e-4)
    assert cp.price_per_volume(DIK_I, DIK_PRICES) == pytest.approx(0.634, abs=5e-4)


def test_same_volume_substitution():
    p = cp.same_volume_phr(50.0, 1.80, 2.62)
    assert p / 2.62 == pytest.approx(50.0 / 1.80)


def test_phr_for_volume_fraction_roundtrip():
    base = {"каучук": (100.0, 0.92), "масло": (10.0, 1.0)}
    p = cp.phr_for_volume_fraction(base, 1.8, 0.2)
    r = dict(base, ТУ=(p, 1.8))
    assert cp.volume_fractions(r)["ТУ"] == pytest.approx(0.2)
    assert cp.phr_for_volume_fraction(base, 1.8, 0.0) == 0.0
    with pytest.raises(ValueError):
        cp.phr_for_volume_fraction(base, 1.8, 1.0)


def test_batch():
    assert cp.batch_mass(270, 0.75, 1.0) == pytest.approx(202.5)   # Дик: «203 кг»
    m = cp.batch_masses(DIK_I, 173.5)
    assert m["SBR 1500"] == pytest.approx(100.0) and sum(m.values()) == pytest.approx(173.5)
