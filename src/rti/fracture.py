"""Механика разрушения эластомеров: энергия раздира и рост трещины.

Энергия раздира T — энергия, освобождаемая при продвижении трещины на единицу
площади (в недеформированном состоянии): T = −(∂W/∂A) при постоянных
перемещениях. Всё в СИ (Дж/м², Дж/м³, м, Н, м/с), кроме `duncan_energy`, где
константы взяты из статьи-источника (мм/с и кДж/м²).
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

from .hyperelastic import invariants


# --- Образцы ------------------------------------------------------------------

def energy_density(lam, mode, C1, C2=0.0):
    """Плотность энергии деформации Муни–Ривлина, Дж/м³ (C₁, C₂ — в Па)."""
    I1, I2 = invariants(lam, mode)
    return C1 * (I1 - 3) + C2 * (I2 - 3)


def edge_cut_k(lam):
    """Коэффициент k(λ) для полосы с краевым надрезом: оценка π/√λ."""
    return np.pi / np.sqrt(lam)


def edge_cut_energy(cut, U, k):
    """Полоса с краевым надрезом глубины cut: T = 2kcU."""
    return 2 * k * cut * U


def pure_shear_energy(U, height):
    """Широкая полоса с длинным надрезом («чистый сдвиг»): T = U·h₀."""
    return U * height


def trouser_energy(force, thickness, lam=1.0, leg_width=0.0, U=0.0):
    """Образец «брюки»: T = 2λF/h − 2wU; w — ширина одной «штанины»,
    λ и U — кратность и плотность энергии в ней."""
    return 2 * lam * force / thickness - 2 * leg_width * U


def critical_stretch(T, cut, C1, C2=0.0, k=edge_cut_k, lam_max=20.0):
    """Кратность, при которой полоса с краевым надрезом достигает энергии T."""
    f = lambda lam: edge_cut_energy(cut, energy_density(lam, "UT", C1, C2), k(lam)) - T
    return brentq(f, 1 + 1e-9, lam_max)


# --- Скорость роста -------------------------------------------------------------

def gent_ratio(rate, dT):
    """T/T₀ аморфной ненаполненной резины: 1 + 2,5·10⁴(R·a_T)^0,24;
    dT = T − T_g, lg a_T = −17,5·dT/(52 + dT) (Марк и др., гл. 10, ур. 19–20)."""
    aT = 10 ** (-17.5 * dT / (52 + dT))
    return 1 + 2.5e4 * (np.asarray(rate, float) * aT) ** 0.24


def duncan_energy(rate_mm, lgBs, bs, Td, lgBf, bf=4 / 3):
    """T, кДж/м², при скорости rate_mm, мм/с: медленный вклад (не больше Td)
    плюс быстрый (Duncan et al., 2025, ур. 5–7)."""
    c = np.asarray(rate_mm, float)
    slow = np.minimum((c / 10**lgBs) ** (1 / bs), Td)
    return slow + (c / 10**lgBf) ** (1 / bf)


def static_lifetime(cut0, q, B, beta, cut1=np.inf):
    """Время роста надреза от cut0 до cut1 при T = q·c (q = 2kU) и ċ = B·T^β."""
    p = beta - 1
    end = 0.0 if np.isinf(cut1) else cut1 ** (-p)
    return (cut0 ** (-p) - end) / (p * B * q**beta)


# --- Численный расчёт k(λ) --------------------------------------------------------

def _mesh(nx, ny, width, height, cut, n_cut):
    """Сетка верхней половины полосы, сгущённая к вершине надреза."""
    s = np.linspace(0, 1, n_cut + 1)
    left = cut * (1 - (1 - s) ** 1.7)
    right = cut + (width - cut) * np.linspace(0, 1, nx - n_cut + 1)[1:] ** 2.2
    x = np.concatenate([left, right])
    y = height * np.linspace(0, 1, ny + 1) ** 2.4
    X, Y = np.meshgrid(x, y)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    i, j = np.meshgrid(np.arange(nx), np.arange(ny))
    a = (j * (nx + 1) + i).ravel()
    b, c, d = a + 1, a + nx + 2, a + nx + 1
    return nodes, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])]), x


def cut_strip_k(lams, cut=0.1, width=1.0, height=2.0, nx=40, ny=30, n_cut=17):
    """k(λ) для неогуковской полосы с надрезом методом конечных элементов.

    Плоское напряжённое состояние, несжимаемость: W/C₁ = tr FᵀF + (det F)⁻² − 3.
    Считается половина полосы (симметрия), концы сдвигаются жёстко по y и
    свободны по x. k = ΔW/(c²U), ΔW — потеря энергии из-за надреза.
    lams — возрастающий ряд кратностей; возвращается массив k.
    """
    nodes, tri, x = _mesh(nx, ny, width, height, cut, n_cut)
    P = nodes[tri]
    J = np.stack([P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]], axis=2)
    area = np.linalg.det(J) / 2
    inv = np.linalg.inv(J)
    grad = np.stack([-inv[:, 0] - inv[:, 1], inv[:, 0], inv[:, 1]], axis=1)  # (el, узел, ось)
    dof = np.stack([2 * tri, 2 * tri + 1], axis=2).reshape(len(tri), 6)
    B = np.zeros((len(tri), 4, 6))                          # F = (F11, F12, F21, F22)
    for a in range(3):
        B[:, 0, 2 * a], B[:, 1, 2 * a] = grad[:, a, 0], grad[:, a, 1]
        B[:, 2, 2 * a + 1], B[:, 3, 2 * a + 1] = grad[:, a, 0], grad[:, a, 1]
    n = 2 * len(nodes)
    top = np.flatnonzero(np.isclose(nodes[:, 1], height))
    bottom = np.arange(nx + 1)
    cof = np.array([[0, 0, 0, 1], [0, 0, -1, 0], [0, -1, 0, 0], [1, 0, 0, 0.0]])
    rows, cols = np.repeat(dof, 6, axis=1).ravel(), np.tile(dof, (1, 6)).ravel()

    def solve(intact):
        held = bottom if intact else bottom[x >= cut - 1e-12]
        fixed = np.concatenate([2 * top + 1, 2 * held + 1, [2 * nx]])   # один узел держит x
        free = np.setdiff1d(np.arange(n), fixed)
        u, energies = nodes.ravel().copy(), []
        for L in path:
            ratio = (L * height) / u[2 * top[0] + 1]
            u[1::2] *= ratio
            u[0::2] = width + (u[0::2] - width) / np.sqrt(ratio)
            for _ in range(60):
                F = np.einsum("eij,ej->ei", B, u[dof])
                D = F[:, 0] * F[:, 3] - F[:, 1] * F[:, 2]
                g = F @ cof
                S = 2 * F - 2 * g / D[:, None] ** 3
                H = (2 * np.eye(4) - 2 * cof / D[:, None, None] ** 3
                     + 6 * np.einsum("ei,ej->eij", g, g) / D[:, None, None] ** 4)
                r = np.zeros(n)
                np.add.at(r, dof, np.einsum("eij,ei,e->ej", B, S, area))
                Ke = np.einsum("eki,ekl,elj,e->eij", B, H, B, area)
                K = sparse.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))
                du = np.zeros(n)
                du[free] = spsolve(K[free][:, free].tocsc(), -r[free])
                step = 1.0                                  # не даём элементам вывернуться
                while True:
                    Fn = np.einsum("eij,ej->ei", B, (u + step * du)[dof])
                    if (Fn[:, 0] * Fn[:, 3] - Fn[:, 1] * Fn[:, 2]).min() > 0:
                        break
                    step /= 2
                u += step * du
                if np.abs(du).max() < 1e-9 * height:
                    break
            else:
                raise RuntimeError("метод Ньютона не сошёлся")
            F = np.einsum("eij,ej->ei", B, u[dof])
            D = F[:, 0] * F[:, 3] - F[:, 1] * F[:, 2]
            energies.append(area @ ((F**2).sum(1) + D**-2 - 3))
        return np.array(energies)

    lams = np.atleast_1d(np.asarray(lams, float))
    path = np.unique(np.concatenate([lams, np.arange(1.15, lams.max(), 0.15)]))
    W0, W1 = solve(True), solve(False)
    k = 2 * (W0 - W1) / (cut**2 * W0 / (width * height))
    return k[np.searchsorted(path, lams)]
