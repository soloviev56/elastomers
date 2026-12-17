"""Формование: прессы, пресс-формы, литьевые машины — инженерные оценки.

Формулы — из учебной и справочной литературы по производству РТИ
(Осошник и др., 2007, разд. о периодическом формовании; «Применение
РТИ», 1986, разд. 3.5.3 и 3.5.5); давления, к.п.д. и коэффициенты
подставляются вызывающим кодом. Единицы — СИ (Н, Па, м², м³, с),
если не оговорено иное.
"""
from __future__ import annotations

import math


def press_nominal_force(p_hydraulic, d_plunger):
    """Номинальное усилие пресса F_н = p·πD²/4 (давление в гидросистеме, диаметр плунжера)."""
    return p_hydraulic * math.pi * d_plunger ** 2 / 4


def press_effective_force(f_nominal, efficiency=0.85):
    """Эффективное усилие, действующее на смесь, в приближении F_э = η·F_н (η = 0,85–0,90)."""
    if not 0 < efficiency <= 1:
        raise ValueError("к.п.д. должен быть в (0, 1]")
    return efficiency * f_nominal


def max_projected_area(force, p_required):
    """Наибольшая суммарная площадь проекции изделий на плоскость разъёма,
    которую усилие `force` может отформовать при давлении `p_required`
    (условие F ≥ S·p*)."""
    return force / p_required


def cavities_compression(force, p_max, s_cavity, s_extra=0.0):
    """Число гнёзд компрессионной формы по условию смыкания
    n ≤ F/(p_макс·S_фп) − S_п/S_фп; возвращает целую часть (не меньше 0).
    S_фп — проекция одного гнезда, S_п — проекция отпрессовки вне гнёзд."""
    n = force / (p_max * s_cavity) - s_extra / s_cavity
    return max(0, math.floor(n + 1e-12))


def cavities_injection_volume(v_shot, v_cavity, v_extra=0.0, compressibility=1.15):
    """Число гнёзд литьевой формы по объёму впрыска
    n ≤ V_p/(1,15·V_фп) − V_п/V_фп (1,15 учитывает сжимаемость смеси)."""
    n = v_shot / (compressibility * v_cavity) - v_extra / v_cavity
    return max(0, math.floor(n + 1e-12))


def cavity_dimension(part_size, shrinkage_percent):
    """Размер гнезда по размеру изделия и усадке Y (%): П = L/(1 − Y/100)."""
    if not 0 <= shrinkage_percent < 100:
        raise ValueError("усадка должна быть в [0, 100) %")
    return part_size / (1 - shrinkage_percent / 100)


def adiabatic_heating(delta_p, rho, cp):
    """Подъём температуры смеси при дросселировании без теплообмена:
    вся работа давления Δp·V диссипирует в теплоту, ΔT = Δp/(ρ·c_p)."""
    return delta_p / (rho * cp)


def productivity(cavities, cycle_min, utilization=0.85, presses=1):
    """Производительность, изделий в час: Q = 60·m·i·α/t_ц
    (m — число этажей пресса или позиций машины, i — гнёзд на этаже/позиции,
    α — коэффициент использования машинного времени, t_ц — цикл, мин)."""
    return 60 * presses * cavities * utilization / cycle_min


def injection_positions(cycle_min, injection_unit_min):
    """Число позиций смыкания, которые обслужит один узел впрыска:
    m = t_ц/(t1 + t2 + t3 + t4), округлённое вниз."""
    return math.floor(cycle_min / injection_unit_min + 1e-12)
