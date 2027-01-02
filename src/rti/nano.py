"""Нанонаполнители: геометрия частиц, модуль, порог протекания, барьерные свойства.

Статья: chemistry/fillers/nanofillers.qmd. Единицы — СИ, если не сказано иное.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SURFACE_FACTOR = {"plate": 2, "rod": 4, "sphere": 6}


def specific_surface(shape, size, rho):
    """Поверхность, м²/кг: пластинка 2/(ρt), стержень 4/(ρd), шар 6/(ρd)."""
    return SURFACE_FACTOR[shape] / (rho * size)


def bragg(two_theta, wavelength=0.15406):
    """Межслоевое расстояние, нм, по углу 2θ в градусах (по умолчанию Cu Kα)."""
    return wavelength / (2 * np.sin(np.radians(two_theta) / 2))


def stack_aspect(width, n, spacing):
    """Отношение ширины пачки из n слоёв к её толщине n·d."""
    return width / (n * spacing)


def halpin_tsai(phi, ratio, xi):
    """E_c/E_m по Халпину–Цаю; ratio = E_f/E_m, xi — параметр формы (2α/3 для пластинок)."""
    eta = (ratio - 1) / (ratio + xi)
    phi = np.asarray(phi, float)
    return (1 + xi * eta * phi) / (1 - eta * phi)


def barrier(phi, aspect, order=1.0):
    """P/P₀ с ориентацией S (Бхарадвадж): S = 1 — поперёк потока, 0 — хаос, −1/2 — вдоль."""
    phi = np.asarray(phi, float)
    return (1 - phi) / (1 + aspect * phi / 2 * (2 / 3) * (order + 0.5))


def aspect_from_barrier(phi, p_ratio):
    """Отношение сторон по измеренному P/P₀ при S = 1."""
    return 2 / phi * ((1 - phi) / p_ratio - 1)


def rod_threshold(aspect, B=1.4):
    """Порог для хаотичных тонких стержней: φ_c = B·v/V_искл = B/(2α)."""
    return B / (2 * np.asarray(aspect, float))


def segment_distance(p, u, q, v):
    """Расстояние между отрезками p + s·u и q + t·v, |s|, |t| ≤ 1/2 (единичные u, v)."""
    w = p - q
    b = np.einsum("...i,...i", u, v)
    d, e = np.einsum("...i,...i", u, w), np.einsum("...i,...i", v, w)
    s = np.clip((b * e - d) / np.maximum(1 - b**2, 1e-12), -0.5, 0.5)
    t = np.clip(b * s + e, -0.5, 0.5)
    s = np.clip(b * t - d, -0.5, 0.5)
    return np.linalg.norm(w + s[..., None] * u - t[..., None] * v, axis=-1)


def simulate_rods(aspect, box=3.0, seed=0, n_max=None):
    """Порог B = n_c·V_искл в опыте: стержни длины 1 бросают в куб, пока кластер не свяжет грани x."""
    rng = np.random.default_rng(seed)
    d = 1 / aspect
    excluded = np.pi / 2 * d
    n = n_max or int(3.0 / excluded * (box + 1) ** 3)
    p = rng.uniform(-0.5, box + 0.5, (n, 3))
    u = rng.normal(size=(n, 3))
    u /= np.linalg.norm(u, axis=1)[:, None]
    rows, cols = [], []
    for i in range(1, n):                       # связи с ранее брошенными
        near = np.flatnonzero(np.abs(p[:i] - p[i]).max(axis=1) < 1 + d)
        hit = near[segment_distance(p[i], u[i], p[near], u[near]) < d]
        rows += [i] * len(hit)
        cols += hit.tolist()
    half = np.abs(u[:, 0]) / 2
    left, right = np.flatnonzero(p[:, 0] - half < 0), np.flatnonzero(p[:, 0] + half > box)
    rows = np.array(rows + [n] * len(left) + [n + 1] * len(right))
    cols = np.array(cols + left.tolist() + right.tolist())
    last = np.where(rows < n, np.maximum(rows, cols), cols)      # когда связь появилась

    def spans(m):
        k = last < m
        g = coo_matrix((np.ones(k.sum()), (rows[k], cols[k])), shape=(n + 2, n + 2))
        label = connected_components(g, directed=False)[1]
        return label[n] == label[n + 1]

    lo, hi = 0, n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if spans(mid) else (mid, hi)
    return hi / (box + 1) ** 3 * excluded
