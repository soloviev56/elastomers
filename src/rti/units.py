"""Единицы измерения (pint) и перевод величин.

Публичные функции rti принимают числа в СИ (или °C для температур), а модуль
помогает приводить пользовательские единицы (мм, мин, м.ч.) к СИ.
"""
from __future__ import annotations

import pint

ureg = pint.UnitRegistry()
Q_ = ureg.Quantity


def to_si(value: float, unit: str) -> float:
    """Перевести value из unit в базовые единицы СИ (число)."""
    return Q_(value, unit).to_base_units().magnitude


def mm_to_m(x: float) -> float:
    return x * 1e-3


def min_to_s(t_min: float) -> float:
    return t_min * 60.0


def c_to_k(temp_c: float) -> float:
    return temp_c + 273.15
