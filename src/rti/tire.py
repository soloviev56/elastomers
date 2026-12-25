"""Резины в шине: потери при разных режимах нагружения, вклад деталей в
сопротивление качению и расход энергии автомобилем.
"""
from __future__ import annotations

import numpy as np

G_ACC = 9.80665

# Показатель n в критерии потерь E″/|E*|ⁿ для трёх простых режимов
MODE_EXPONENT = {"strain": 0, "energy": 1, "stress": 2}


def cycle_loss(E, tan_d, mode, level):
    """Рассеянная за цикл энергия на единицу объёма (Дж/м³ при E в Па).

    E — модуль |E*|. mode и level: "strain" — амплитуда деформации, "stress" —
    амплитуда напряжения, "energy" — произведение амплитуд σ₀ε₀.
    """
    E = np.asarray(E, float)
    sin_d = tan_d / np.sqrt(1 + np.asarray(tan_d, float) ** 2)
    if mode == "strain":
        return np.pi * sin_d * E * level**2
    if mode == "stress":
        return np.pi * sin_d * level**2 / E
    if mode == "energy":
        return np.pi * sin_d * level
    raise ValueError(f"неизвестный режим: {mode}")


def rolling_change(shares, ratios):
    """Во сколько раз изменится сопротивление качению, если потери детали с
    долей shares[k] умножить на ratios[k] (остальные детали не меняются)."""
    return 1 + sum(shares[k] * (ratios[k] - 1) for k in ratios)


def rolling_work(mass, f, distance):
    """Работа против сопротивления качению, Дж: f·m·g·s."""
    return f * mass * G_ACC * distance


def rolling_fuel(mass, f, distance, efficiency, heat_value):
    """Топливо на качение шин: работа, делённая на КПД и теплоту сгорания."""
    return rolling_work(mass, f, distance) / (efficiency * heat_value)
