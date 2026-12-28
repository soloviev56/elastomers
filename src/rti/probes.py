"""Методы исследования структуры: ЯМР-состав БСК, дифракция, рассеяние, срезы.

Длины — в нм, углы — в градусах 2θ, волновое число q — в 1/нм.
"""

import numpy as np
from scipy import constants as const

from . import structure as st

CU_KA = 0.15418                                            # длина волны Cu Kα, нм
# когерентные длины рассеяния нейтронов, фм (NIST)
B_COH = {"H": -3.739, "D": 6.671, "C": 6.646, "O": 5.803, "Si": 4.149}
M_ST, M_BD = st.formula_mass("C8H8"), st.formula_mass("C4H6")


def sbr_from_nmr(aromatic, olefin, vinyl_ch2):
    """Состав БСК по площадям ¹H ЯМР: стирол (% масс.) и винил (% мол. бутадиена).

    aromatic — 5 протонов стирола; vinyl_ch2 — =CH₂ винильного звена (2 H);
    olefin — 2 H звена 1,4 и один протон −CH= винильного звена.
    """
    n_st, n_v = aromatic / 5, vinyl_ch2 / 2
    n_14 = (olefin - n_v) / 2
    n_bd = n_v + n_14
    return 100 * n_st * M_ST / (n_st * M_ST + n_bd * M_BD), 100 * n_v / n_bd


def sbr_nmr_areas(styrene, vinyl):
    """Площади (aromatic, olefin, vinyl_ch2) на один моль бутадиеновых звеньев."""
    n_st = styrene / (100 - styrene) * M_BD / M_ST
    v = vinyl / 100
    return 5 * n_st, 2 * (1 - v) + v, 2 * v


def d_orthorhombic(hkl, abc):
    """Межплоскостное расстояние прямоугольной ячейки."""
    return 1 / np.sqrt(sum((h / a)**2 for h, a in zip(hkl, abc)))


def two_theta(d, wavelength=CU_KA):
    """Угол рассеяния 2θ по уравнению Вульфа–Брэгга, градусы."""
    return 2 * np.degrees(np.arcsin(wavelength / (2 * d)))


def scherrer(width, tth, wavelength=CU_KA, K=0.9):
    """Размер кристаллита, нм, по ширине пика width (градусы 2θ, на полувысоте)."""
    return K * wavelength / (np.radians(width) * np.cos(np.radians(tth / 2)))


def crystal_density(abc, units, M, beta=90.0):
    """Плотность кристалла, г/см³: units звеньев массой M в ячейке abc (нм)."""
    volume = np.prod(abc) * np.sin(np.radians(beta)) * 1e-21
    return units * M / (const.N_A * volume)


def debye(q, Rg):
    """Форм-фактор гауссова клубка (Дебай), P(0) = 1."""
    x = (np.asarray(q, dtype=float) * Rg)**2
    small = x < 1e-3
    y = np.where(small, 1.0, x)
    return np.where(small, 1 - x / 3, 2 * (np.exp(-y) - 1 + y) / y**2)


def guinier_radius(q, intensity):
    """Кажущийся R_g из наклона ln I(q²)."""
    return np.sqrt(-3 * np.polyfit(np.asarray(q)**2, np.log(intensity), 1)[0])


def scattering_length_density(atoms, density, M=None):
    """Плотность длины рассеяния нейтронов, 10⁻⁴ нм⁻² (= 10⁻⁶ Å⁻²).

    atoms — {элемент: число}; density — г/см³; M — масса звена, г/моль.
    """
    mass = {"H": 1.008, "D": 2.014, "C": 12.011, "O": 15.999, "Si": 28.086}
    M = M or sum(mass[e] * n for e, n in atoms.items())
    b = sum(B_COH[e] * n for e, n in atoms.items()) * 1e-6     # нм
    return b * density * const.N_A / M * 1e-21 * 1e4


def section_mean_ratio(t_over_R):
    """Средний видимый радиус сфер на срезе толщиной t, доля истинного R (вид на просвет)."""
    t = np.asarray(t_over_R, dtype=float)
    return (t + np.pi / 2) / (t + 2)


def section_radii(R, t, n, rng):
    """Видимые радиусы n сфер радиуса R, попавших в срез толщиной t (моделирование)."""
    z = rng.uniform(-R, t + R, n)                          # центр; срез занимает 0…t
    gap = np.clip(np.maximum(-z, z - t), 0, None)
    return np.sqrt(R**2 - gap**2)
