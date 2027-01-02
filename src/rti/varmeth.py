"""Вариационные методы на задаче о сжатии привулканизированного диска.

Статья: products/calculation/variational-methods.qmd. Толщина h = 1, G = 1, осадка ε = 1,
Φ = R/2 — фактор формы. Возвращаются модули сжатия E_c/G.
"""

import numpy as np


def book_ritz(Phi, terms=1):
    """Ритц с синусами, u = r·Σ A_k sin πkz (Лавендел, пример 19 при β = 0)."""
    k = np.arange(1, 2 * terms, 2)
    return 1 / np.sum(8 / (np.pi**2 * k**2 * (3 + k**2 * np.pi**2 * Phi**2 / 2)))


def cubic(Phi):
    """Ритц с одной кубической функцией w."""
    return 3.6 + 6 * np.asarray(Phi, float)**2


def kantorovich(Phi, kind="disk"):
    """Точный минимум по всем w = f(z)."""
    c, x = (3, np.sqrt(6) / (2 * Phi)) if kind == "disk" else (4, np.sqrt(3) / Phi)
    return c / (1 - np.tanh(x) / x)


def galerkin_cos(Phi):
    """Бубнов–Галёркин, u ~ 1 + cos 2πz (Лавендел, пример 25)."""
    return 3 + np.pi**2 * np.asarray(Phi, float)**2


def _gauss(n, a, b):
    x, w = np.polynomial.legendre.leggauss(n)
    return (a + b) / 2 + (b - a) / 2 * x, (b - a) / 2 * w


def ritz2d(Phi, nr=3, nz=3):
    """Ритц в перемещениях с точной несжимаемостью:
    w = −(3z/2 − 2z³) + Σ a_ij (i+1)·ρ^{2i}·f_j(z), u подобрано по условию несжимаемости;
    f_j = z(1 − 4z²)²·z^{2j}. Верхняя оценка."""
    R = 2 * Phi
    (r, wr), (z, wz) = _gauss(nr + 12, 0, R), _gauss(nz + 12, 0, 0.5)
    r, z = r[:, None], z[None, :]
    W = 2 * np.outer(wr * r[:, 0] * 2 / R**2, wz)               # среднее по объёму
    q = r / R

    def strain(i, f, d, dd):
        """Деформации поля w = (i+1) q^{2i} f, u = −(r/2) q^{2i} f'."""
        er, et = -(2 * i + 1) / 2 * q**(2 * i) * d, -q**(2 * i) * d / 2
        dw = (i + 1) * 2 * i * q**(2 * i - 1) / R * f if i else 0 * (r * f)
        return np.array([er, et, (i + 1) * q**(2 * i) * d, (dw - r / 2 * q**(2 * i) * dd) / np.sqrt(2)])
    base = -strain(0, 1.5 * z - 2 * z**3, 1.5 - 6 * z**2, -12 * z)
    P = np.polynomial.Polynomial
    F = []
    for j in range(nz):
        f = P([0, 1, 0, -8, 0, 16]) * P([0] * (2 * j) + [1])
        F += [strain(i, f(z), f.deriv()(z), f.deriv(2)(z)) for i in range(nr)]
    dot = lambda a, b: 2 * np.einsum("kij,kij,ij", a, b, W)
    c0 = dot(base, base)
    if not F:
        return c0
    A = np.array([[dot(a, b) for b in F] for a in F]); g = np.array([dot(base, a) for a in F])
    s = 1 / np.sqrt(np.diag(A))
    y = np.linalg.lstsq(A * np.outer(s, s), g * s, rcond=1e-12)[0]
    return c0 - y @ (g * s)


def stress_bound(Phi, n=4, mz=2):
    """Ритц в напряжениях: поле в равновесии, боковая поверхность свободна. Нижняя оценка.
    τ = −z^m g(r), σ_r = σ_θ = −m z^{m−1}∫_r^R g, σ_z = z^{m+1}/(m+1)·(rg)'/r + q(r)."""
    R = 2 * Phi
    (r, wr), (z, wz) = _gauss(2 * n + 12, 0, R), _gauss(12, 0, 0.5)
    r, z = r[:, None], z[None, :]
    W = 2 * np.outer(wr * r[:, 0] * 2 / R**2, wz)
    q = r / R
    fields, force = [], []
    for j in range(n):                                          # q(r) = q^{2j}
        fields.append([0 * r * z, 0 * r * z, q**(2 * j) + 0 * z, 0 * r * z]); force.append(1 / (j + 1))
    for m in range(1, 2 * mz, 2):
        for i in range(1, n + 1):                               # g = q(1 − q^{2i})
            integ = R * ((1 - q**2) / 2 - (1 - q**(2 * i + 2)) / (2 * i + 2))
            div = (2 - (2 * i + 2) * q**(2 * i)) / R
            sr = -m * z**(m - 1) * integ
            fields.append([sr, sr, z**(m + 1) / (m + 1) * div, -z**m * q * (1 - q**(2 * i)) * np.sqrt(2)])
            force.append(0.0)                                   # ∫ div·r dr = 0
    S, P = np.array(fields), np.array(force)
    tr = S[:, 0] + S[:, 1] + S[:, 2]
    C = (np.einsum("akij,bkij,ij->ab", S, S, W) - np.einsum("aij,bij,ij->ab", tr, tr, W) / 3) / 2   # 2U* при G = 1
    s = 1 / np.sqrt(np.diag(C) + 1e-300)
    y = np.linalg.lstsq(C * np.outer(s, s), P * s, rcond=1e-12)[0]
    return y @ (P * s)                                          # P²/(2U*) максимально = PᵀC⁻¹P


def hermite(Phi, n):
    """Тот же функционал Канторовича, w — кубические сплайны Эрмита на n элементах по толщине."""
    L = 1 / n
    x, w = _gauss(4, 0, 1)
    d1 = np.array([6 * x**2 - 6 * x, L * (1 - 4 * x + 3 * x**2), 6 * x - 6 * x**2, L * (3 * x**2 - 2 * x)]) / L
    d2 = np.array([12 * x - 6, L * (6 * x - 4), 6 - 12 * x, L * (6 * x - 2)]) / L**2
    ke = L * (3 * np.einsum("iq,jq,q", d1, d1, w) + Phi**2 / 2 * np.einsum("iq,jq,q", d2, d2, w))
    K = np.zeros((2 * n + 2,) * 2)
    for e in range(n):
        K[2 * e:2 * e + 4, 2 * e:2 * e + 4] += ke
    y = np.zeros(2 * n + 2)
    y[-2] = -1.0                                                # w(верх) = −1, наклоны у плит нулевые
    free = np.arange(2, 2 * n)
    if len(free):
        y[free] = np.linalg.solve(K[np.ix_(free, free)], -K[np.ix_(free, [2 * n])][:, 0] * y[-2])
    return y @ K @ y


def penalty(Phi, K):
    """Ритц при независимых u = A·r(1 − 4z²), w = −z и объёмном модуле K: запирание."""
    R = 2 * Phi
    z, w = _gauss(6, 0, 0.5)
    w = 2 * w
    b = 1 - 4 * z**2
    dev = lambda A: 2 * (2 * (A * b)**2 + 1 - (2 * A * b - 1)**2 / 3) + (8 * A * z)**2 * R**2 / 2
    E = lambda A: np.sum(w * (dev(A) + K * (2 * A * b - 1)**2))
    c = E(0.0); a2 = (E(1.0) + E(-1.0)) / 2 - c; a1 = (E(1.0) - E(-1.0)) / 2
    return c - a1**2 / (4 * a2), -a1 / (2 * a2)


def mixed(Phi):
    """То же со смешанным функционалом и одним давлением на весь диск: A = 3/4."""
    R = 2 * Phi
    z, w = _gauss(6, 0, 0.5)
    b, A = 1 - 4 * z**2, 0.75
    return np.sum(2 * w * (2 * (2 * (A * b)**2 + 1 - (2 * A * b - 1)**2 / 3) + (8 * A * z)**2 * R**2 / 2))
