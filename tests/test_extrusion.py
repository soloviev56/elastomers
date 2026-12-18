import numpy as np
import pytest

from rti import extrusion as ex


def test_shape_factors_limits():
    # мелкий канал — пластины; при H/W = 1 F_d = 0,50 > F_p = 0,42 (Тадмор, рис. 10.16)
    assert ex.shape_factor_drag(0.01) == pytest.approx(1.0, abs=0.01)
    assert ex.shape_factor_pressure(0.01) == pytest.approx(1.0, abs=0.01)
    assert ex.shape_factor_drag(1.0) == pytest.approx(0.500, abs=0.005)
    assert ex.shape_factor_pressure(1.0) == pytest.approx(0.422, abs=0.005)


def test_square_pitch_angle():
    th, W = ex.screw_geometry(1.0, 1.0, 0.0)
    assert np.degrees(th) == pytest.approx(17.66, abs=0.01)   # tg θ = 1/π
    assert W == pytest.approx(np.cos(th))


def test_drag_flow_plates():
    # без F_d: Q = πND·cosθ·W·H/2
    D, Ls, e, H, N = 0.1, 0.1, 0.01, 0.01, 60
    th, W = ex.screw_geometry(D, Ls, e)
    q = ex.drag_flow(D, Ls, e, H, N, shape=False)
    assert q == pytest.approx(np.pi * D * np.cos(th) * W * H / 2)
    assert ex.drag_flow(D, Ls, e, H, N) < q


def test_line_output_and_swell():
    assert ex.line_output(12, 2.5e-4, 1150, 2) == pytest.approx(414.0)
    assert ex.swell_ratio(123, 118, 1.0, 0.5604) == pytest.approx(1.86, abs=0.01)
