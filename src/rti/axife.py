"""Учебный решатель линейной задачи для резинового тела вращения или длинного бруса.

Неизвестные — перемещения и давление (смешанная постановка): элементы с девятью
узлами (перемещение — биквадратичное, давление — линейное внутри элемента).
Поэтому K = ∞ допустимо. Статьи: products/calculation/*.qmd.

Тело вращения, гармоника n:  u = U(r,z)·cos nθ,  v = V(r,z)·sin nθ,  w = W(r,z)·cos nθ;
при n = 0  v = V(r,z) — кручение. Плоская задача (plane=True): r, z — обычные
координаты x, z сечения, u и w — перемещения в нём, v — вдоль длинной оси; толщина 1.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

_g, _w = np.polynomial.legendre.leggauss(3)
XI, ETA = (a.ravel() for a in np.meshgrid(_g, _g, indexing="ij"))
WG = np.outer(_w, _w).ravel()


def _shape(xi, eta):
    """Девять функций формы и их производные по местным координатам."""
    f = lambda t: np.array([t * (t - 1) / 2, 1 - t**2, t * (t + 1) / 2])
    d = lambda t: np.array([t - 0.5, -2 * t, t + 0.5])
    a, b, da, db = f(xi), f(eta), d(xi), d(eta)
    return (np.einsum("i,j->ij", x, y).ravel() for x, y in ((a, b), (da, b), (a, db)))


@dataclass
class Mesh:
    """Сетка nr × nz; узлы занумерованы [i, j], i — вдоль s, j — вдоль t."""
    xy: np.ndarray      # (узлы, 2)
    el: np.ndarray      # (элементы, 9)
    shape: tuple        # число узлов по s и t

    def side(self, name):
        """Номера узлов стороны: s0, s1, t0, t1."""
        a = np.arange(len(self.xy)).reshape(self.shape)
        return {"s0": a[0], "s1": a[-1], "t0": a[:, 0], "t1": a[:, -1]}[name]


def mesh(fun, ns, nt, bias_s=0.0, bias_t=0.0):
    """Сетка из ns × nt элементов; fun(s, t) → (r, z) при s, t ∈ [0, 1].
    bias ∈ [0, 1) — сгущение к обоим краям отрезка."""
    grade = lambda n, b: (lambda q: q - b * np.sin(2 * np.pi * q) / (2 * np.pi))(np.linspace(0, 1, 2 * n + 1))
    S, T = np.meshgrid(grade(ns, bias_s), grade(nt, bias_t), indexing="ij")
    r, z = np.broadcast_arrays(*fun(S, T))
    idx = np.arange(S.size).reshape(S.shape)
    el = [idx[2 * i:2 * i + 3, 2 * j:2 * j + 3].ravel() for i in range(ns) for j in range(nt)]
    return Mesh(np.column_stack([np.ravel(r), np.ravel(z)]), np.array(el), S.shape)


def block(r1, r2, h, ns, nt, **kw):
    """Прямоугольное сечение: r от r1 до r2, z от 0 до h."""
    return mesh(lambda s, t: (r1 + (r2 - r1) * s, h * t), ns, nt, **kw)


def _strain(m, xi, eta, n, plane):
    """Матрицы деформаций (элементы, 6, 27) в местной точке, якобиан, координаты.
    Порядок: ε_r, ε_θ, ε_z, γ_rz, γ_rθ, γ_θz."""
    N, Nx, Ne = _shape(xi, eta)
    X = m.xy[m.el]
    J = np.einsum("kn,enc->ekc", np.array([Nx, Ne]), X)
    det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
    D = np.linalg.solve(J, np.broadcast_to(np.array([Nx, Ne]), (len(J), 2, 9)))
    dr, dz = D[:, 0], D[:, 1]
    r = X[:, :, 0] @ N
    B = np.zeros((len(J), 6, 27))
    U, V, W = slice(0, 9), slice(9, 18), slice(18, 27)
    B[:, 0, U], B[:, 2, W], B[:, 3, U], B[:, 3, W] = dr, dz, dz, dr
    B[:, 4, V], B[:, 5, V] = dr, dz
    if not plane:
        q = N[None] / np.maximum(r, 1e-12 * np.abs(X).max())[:, None]      # на оси — почти ноль
        B[:, 1, U], B[:, 1, V] = q, n * q
        B[:, 4, V] -= q
        B[:, 4, U], B[:, 5, W] = -n * q, -n * q
    return B, det, np.column_stack([r, X[:, :, 1] @ N])


@dataclass
class Solution:
    mesh: Mesh
    u: np.ndarray       # (узлы, 3): U, V, W
    q: np.ndarray       # (элементы, 3): среднее напряжение a + b·ξ + c·η
    energy2: float      # удвоенная энергия деформации = сила × перемещение
    reaction: np.ndarray  # (узлы, 3): узловые силы (после интегрирования по θ)
    G: float
    n: int
    plane: bool

    def stress(self, xi=0.0, eta=0.0):
        """Координаты и амплитуды σ_r, σ_θ, σ_z, τ_rz, τ_rθ, τ_θz в местной точке всех элементов."""
        B, _, x = _strain(self.mesh, xi, eta, self.n, self.plane)
        e = np.einsum("eij,ej->ei", B, np.concatenate([self.u[self.mesh.el, c] for c in range(3)], axis=1))
        s = self.G * e * np.array([2, 2, 2, 1, 1, 1])
        p = self.q @ np.array([1, xi, eta])
        s[:, :3] += (p - 2 * self.G * e[:, :3].sum(1) / 3)[:, None]
        return x, s


def solve(m, G, fixed, K=np.inf, n=0, plane=False, body=None, traction=None):
    """Решить задачу. fixed — список (узлы, компонента 0/1/2, значение или массив);
    body — (b_r, b_θ, b_z), функция (r, z) или числа; остальные поверхности свободны.
    traction — список (узлы стороны по порядку, давление p): нагрузка −p·нормаль; нормаль
    направлена вправо по ходу обхода узлов."""
    ne, nn = len(m.el), len(m.xy)
    turn = 1.0 if plane else (2 * np.pi if n == 0 else np.pi)
    dof = np.concatenate([m.el + c * nn for c in range(3)], axis=1)
    vol = np.array([1, 1, 1, 0, 0, 0.0])
    D = np.diag([2, 2, 2, 1, 1, 1.0]) - 2 / 3 * np.outer(vol, vol)
    A, C, Mp = np.zeros((ne, 27, 27)), np.zeros((ne, 27, 3)), np.zeros((ne, 3, 3))
    f = np.zeros(3 * nn)
    for xi, eta, wg in zip(XI, ETA, WG):
        B, det, x = _strain(m, xi, eta, n, plane)
        w = wg * np.abs(det) * turn * (1 if plane else x[:, 0])
        P = np.array([1, xi, eta])
        A += G * np.einsum("e,eki,kl,elj->eij", w, B, D, B, optimize=True)
        C += np.einsum("e,eki,k,p->eip", w, B, vol, P, optimize=True)
        Mp += np.einsum("e,p,q->epq", w, P, P)
        if body is not None:
            b = body(x[:, 0], x[:, 1]) if callable(body) else body
            N = next(iter(_shape(xi, eta)))
            for c in range(3):
                np.add.at(f, m.el + c * nn, np.einsum("e,i->ei", w * b[c], N))
    for nodes, p in traction or []:
        for a in range(0, len(nodes) - 2, 2):                # кромка из трёх узлов
            k = nodes[a:a + 3]
            for t, wt in zip(_g, _w):
                N = np.array([t * (t - 1) / 2, 1 - t**2, t * (t + 1) / 2])
                d = np.array([t - 0.5, -2 * t, t + 0.5]) @ m.xy[k]
                q = wt * turn * (1 if plane else N @ m.xy[k, 0]) * p
                f[k] -= q * d[1] * N
                f[k + 2 * nn] += q * d[0] * N
    pdof = 3 * nn + np.arange(3 * ne).reshape(ne, 3)
    ij = lambda R, S: (np.repeat(R, S.shape[1], 1).ravel(), np.tile(S, (1, R.shape[1])).ravel())
    size = 3 * nn + 3 * ne
    parts = [(A, *ij(dof, dof)), (C, *ij(dof, pdof)), (C.transpose(0, 2, 1), *ij(pdof, dof))]
    if np.isfinite(K):
        parts.append((-Mp / K, *ij(pdof, pdof)))
    S = sparse.csr_matrix((np.concatenate([a.ravel() for a, _, _ in parts]),
                           (np.concatenate([i for _, i, _ in parts]), np.concatenate([j for _, _, j in parts]))), (size, size))
    x, known = np.zeros(size), np.zeros(size, bool)
    for nodes, c, val in fixed:
        x[np.asarray(nodes) + c * nn] = val
        known[np.asarray(nodes) + c * nn] = True
    rhs = np.concatenate([f, np.zeros(3 * ne)]) - S @ x
    free = ~known
    x[free] = splu(S[free][:, free].tocsc()).solve(rhs[free])
    res = S @ x
    u = x[:3 * nn]
    return Solution(m, u.reshape(3, nn).T, x[3 * nn:].reshape(ne, 3), float(u @ res[:3 * nn]),
                    (res[:3 * nn] - f).reshape(3, nn).T, G, n, plane)
