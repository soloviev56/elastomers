import numpy as np
import pytest

from rti import axife as fe
from rti import linel as le


@pytest.mark.parametrize("K", [np.inf, 50.0])
def test_tube_under_pressure(K):
    m = fe.block(20, 50, 10, 8, 2)
    ends = np.concatenate([m.side("t0"), m.side("t1")])
    every = np.arange(len(m.xy))
    s = fe.solve(m, 1.0, [(ends, 2, 0), (every, 1, 0)], K=K, traction=[(m.side("s0")[::-1], 0.1)])
    assert s.u[m.side("s0"), 0] == pytest.approx(le.tube_free(20.0, 20, 50, 0.1, 1.0, K)[0], rel=1e-4)
    x, sg = s.stress()
    assert sg[:, 1] == pytest.approx(le.tube_free(x[:, 0], 20, 50, 0.1, 1.0, K)[2], abs=5e-4)
    assert sg[:, 0] == pytest.approx(le.tube_free(x[:, 0], 20, 50, 0.1, 1.0, K)[1], abs=5e-4)


def test_uniform_compression_lubricated():
    """Смазанный сплошной цилиндр: σ = −3Gε, радиальное расширение εr/2."""
    m = fe.block(0, 2, 1, 3, 2)
    b, t, ax, every = m.side("t0"), m.side("t1"), m.side("s0"), np.arange(len(m.xy))
    s = fe.solve(m, 2.0, [(b, 2, 0), (t, 2, -0.01), (ax, 0, 0), (every, 1, 0)])
    assert s.u[:, 0] == pytest.approx(0.005 * m.xy[:, 0], abs=1e-9)
    assert s.energy2 / 0.01 == pytest.approx(3 * 2 * 0.01 * np.pi * 4)
    assert s.reaction[t, 2].sum() == pytest.approx(-3 * 2 * 0.01 * np.pi * 4)


def test_plane_strip_in_lubricated_press():
    m = fe.block(-1, 1, 1, 4, 2)
    b, t, every = m.side("t0"), m.side("t1"), np.arange(len(m.xy))
    s = fe.solve(m, 1.0, [(b, 2, 0), (t, 2, -0.01), (b[len(b) // 2:len(b) // 2 + 1], 0, 0), (every, 1, 0)], plane=True)
    assert s.energy2 / 0.01 == pytest.approx(4 * 0.01 * 2)          # плоская деформация: 4Gε


def test_centrifugal_layer_is_motionless():
    m = fe.block(0.08, 0.1, 0.02, 4, 1)
    ends, every = np.concatenate([m.side("t0"), m.side("t1")]), np.arange(len(m.xy))
    rho, om = 1100.0, 300.0
    s = fe.solve(m, 1e6, [(ends, 2, 0), (m.side("s0"), 0, 0), (every, 1, 0)], body=lambda r, z: (rho * om**2 * r, 0 * r, 0 * r))
    x, sg = s.stress()
    assert np.abs(s.u).max() < 1e-7
    assert sg[:, 0] == pytest.approx(rho * om**2 * (0.01 - x[:, 0]**2) / 2, rel=2e-2, abs=300)
