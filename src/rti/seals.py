"""Кольца круглого сечения: сжатие с допусками, сила и контактное давление,
заполнение канавки, протечка через щель. СИ, если не оговорено иное.

`compress_ring` — численная проверка формулы Линдли: плоская деформация
несжимаемого неогуковского круга между гладкими плитами.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


# --- Геометрия ----------------------------------------------------------------

def squeeze(d2, H):
    """Сжатие сечения d2 в посадочном месте высотой H."""
    return 1 - np.asarray(H, float) / d2


def squeeze_range(d2, d2_tol, H, H_tol, stretch=0.0):
    """Наименьшее и наибольшее сжатие: d2 ± d2_tol, высота от H до H + H_tol;
    stretch — натяг по внутреннему диаметру (сечение уменьшается в √(1+Δ))."""
    k = 1 / np.sqrt(1 + stretch)
    return squeeze(k * (d2 - d2_tol), H + H_tol), squeeze(k * (d2 + d2_tol), H)


def groove_fill(d2, H, B, swell=0.0):
    """Доля сечения канавки B×H, занятая кольцом с объёмным набуханием swell."""
    return np.pi * d2**2 / 4 * (1 + swell) / (B * H)


# --- Сила и давление ------------------------------------------------------------

def lindley(eps):
    """Безразмерная сила f = F/(E·d) на единицу длины кольца (Линдли)."""
    eps = np.asarray(eps, float)
    return 1.25 * eps**1.5 + 50 * eps**6


def contact_width(f):
    """Ширина площадки контакта b/d по Герцу для ν = 0,5: √(6f/π)."""
    return np.sqrt(6 * np.asarray(f, float) / np.pi)


def peak_pressure(f):
    """Наибольшее контактное давление p₀/E = 4f/(π·b/d) (эпюра Герца)."""
    return 4 * np.asarray(f, float) / (np.pi * contact_width(f))


# --- Протечка ---------------------------------------------------------------------

def slot_leak(u, length, width, dp, eta):
    """Поток жидкости, м³/с, через щель высотой u: L·u³Δp/(12ηb);
    length — длина уплотняемой линии, width — ширина контакта вдоль потока."""
    return length * u**3 * dp / (12 * eta * width)


# --- Численная проверка --------------------------------------------------------------

def _disc_mesh(n):
    """Четверть единичного круга из (n × n) четырёхугольников."""
    s = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(s, s)
    x, y = X * np.sqrt(1 - Y**2 / 2), Y * np.sqrt(1 - X**2 / 2)
    a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    return np.column_stack([x.ravel(), y.ravel()]), np.column_stack([a, a + 1, a + n + 2, a + n + 1])


def compress_ring(eps_max, n=16, steps=14, bulk=300.0, hoop_free=False):
    """Сжатие круга диаметром 1 между гладкими плитами.

    hoop_free=False — плоская деформация: длина окружности кольца неизменна
    (кольцо удержано стенкой канавки). hoop_free=True — кольцо свободно
    меняет длину: окружная кратность однородна, окружная сила равна нулю.

    Неогуковский материал с E = 1 (G = 1/3), объёмный модуль bulk·G,
    давление постоянно по элементу. Возвращает список словарей: eps,
    force = F/(E·d), width = b/d, peak = p₀/E (по узловым силам), hoop —
    окружная кратность.
    """
    nodes, el = _disc_mesh(n)
    nodes = nodes * 0.5
    G, K = 1 / 3, bulk / 3
    g = 1 / np.sqrt(3)
    sf = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    dNs, wV = [], []
    for gp in g * sf:
        dN = 0.25 * np.column_stack([sf[:, 0] * (1 + sf[:, 1] * gp[1]), sf[:, 1] * (1 + sf[:, 0] * gp[0])])
        J = np.einsum("ai,eaj->eij", dN, nodes[el])
        dNs.append(np.einsum("ai,eij->eaj", dN, np.linalg.inv(J)))
        wV.append(np.linalg.det(J))
    dN, w = np.array(dNs), np.array(wV)                     # (g, e, a, i), (g, e)
    vol = w.sum(0)
    ne = len(el)
    dof = np.stack([2 * el, 2 * el + 1], axis=2).reshape(ne, 8)
    I, Jc = np.repeat(dof, 8, 1).ravel(), np.tile(dof, (1, 8)).ravel()
    N = 2 * len(nodes)
    r = np.hypot(*nodes.T)
    rim = np.where(r > 0.5 - 1e-9)[0]
    base = np.concatenate([2 * np.where(nodes[:, 0] < 1e-12)[0], 2 * np.where(nodes[:, 1] < 1e-12)[0] + 1])
    u = np.zeros(N)
    active = np.zeros(len(rim), bool)
    lz, out = 1.0, []

    def assemble(u, lz):
        ue = u[dof].reshape(ne, 4, 2)
        F = np.eye(2) + np.einsum("eai,geaj->geij", ue, dN)
        Jd = np.linalg.det(F)
        Fi = np.linalg.inv(F)
        gx = np.einsum("geaj,geji->geai", dN, Fi)           # ∂N/∂x
        Jd = Jd * lz
        p = K * ((w * Jd).sum(0) / vol - 1)                 # среднее по элементу
        fe = np.einsum("ge,geaj,geij->eai", w, dN, G * (F - np.swapaxes(Fi, 2, 3)))
        B = np.einsum("ge,geai->eai", w * Jd, gx)
        fe += p[:, None, None] * B
        d = np.eye(2)
        Ke = G * np.einsum("ge,geaj,gebj,ik->eaibk", w, dN, dN, d)
        Ke += np.einsum("ge,geak,gebi->eaibk", G * w, gx, gx)
        Ke += np.einsum("e,ge,geai,gebk->eaibk", p, w * Jd, gx, gx)
        Ke -= np.einsum("e,ge,geak,gebi->eaibk", p, w * Jd, gx, gx)
        Ke += np.einsum("e,eai,ebk->eaibk", K / vol, B, B)
        f = np.bincount(dof.ravel(), fe.reshape(ne, 8).ravel(), N)
        hoop = (w * (G * (lz - 1 / lz) + p * Jd / lz)).sum()  # окружная сила
        return f, hoop, sparse.csr_matrix((Ke.reshape(ne, 64).ravel(), (I, Jc)), (N, N))

    def equilibrium(u, active, top, lz):
        """Равновесие при заданной окружной кратности: Ньютон и область контакта."""
        u, active = u.copy(), active.copy()
        for _ in range(60):
            c = 2 * rim[active] + 1
            fixed = np.union1d(base, c)
            free = np.setdiff1d(np.arange(N), fixed)
            for _ in range(30):
                f, _, Km = assemble(u, lz)
                du = np.zeros(N)
                du[c] = top - (nodes[rim[active], 1] + u[c])
                du[free] = spsolve(Km[free][:, free].tocsc(), -f[free] - Km[free][:, fixed] @ du[fixed])
                u += du
                if np.abs(du).max() < 1e-9:
                    break
            else:
                raise RuntimeError(f"нет сходимости при высоте {2 * top:.3f}")
            f, hoop, _ = assemble(u, lz)
            new = np.where(active, f[2 * rim + 1] < 1e-12, nodes[rim, 1] + u[2 * rim + 1] > top + 1e-12)
            if (new == active).all():
                return u, active, f, hoop
            active = new
        raise RuntimeError(f"область контакта не найдена при высоте {2 * top:.3f}")

    active[np.argmax(nodes[rim, 1])] = True
    for eps in np.linspace(0, eps_max, steps + 1)[1:]:
        top = 0.5 * (1 - eps)
        u, active, f, hoop = equilibrium(u, active, top, lz)
        if hoop_free:                                       # секущие по окружной силе
            l0, h0, lz = lz, hoop, lz + 0.01
            for _ in range(20):
                u, active, f, hoop = equilibrium(u, active, top, lz)
                if abs(hoop) < 1e-8:
                    break
                l0, h0, lz = lz, hoop, lz - hoop * (lz - l0) / (hoop - h0)
        q = rim[active][np.argsort(nodes[rim[active], 0])]
        x, fy = nodes[q, 0] + u[2 * q], -f[2 * q + 1]
        force = 2 * fy.sum()
        # эпюра полуэллипса с той же силой: b = 4F/(π p₀); p₀ — из узловых сил у оси
        k = max(3, len(q) // 3)
        edge = (x[k - 1] + x[k]) / 2 if len(q) > k else x[-1]
        a_next = np.sort((nodes[rim, 0] + u[2 * rim])[~active & (nodes[rim, 1] > 0.25)])
        half = (x[-1] + (a_next[0] if len(a_next) else x[-1])) / 2
        out.append(dict(eps=eps, force=force, width=2 * half, peak=fy[:k].sum() / edge, hoop=lz))
    return out
