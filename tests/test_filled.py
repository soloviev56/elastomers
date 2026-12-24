import numpy as np
import pytest

from rti import filled as fl
from rti.hyperelastic import yeoh

C = (1.2286, 0.0055, 0.0007)
OR = (1.5022, 1.3038, 0.0605)


def test_guth_and_occlusion():
    assert fl.guth_gold(0) == 1 and fl.guth_gold(0.2) == pytest.approx(2.064)
    # порошок без пустот сверх плотной упаковки: 1 + 0,02139·oil = 1,46 → φ_c = φ
    assert fl.effective_fraction(0.2, 0.46 / 0.02139) == pytest.approx(0.2)
    assert fl.effective_fraction(0.2, 108) > 0.3


def test_kraus_equilibrium_and_peak():
    m, gc = 0.55, 3.0
    g = np.logspace(-2, 2, 4001)
    kb, km, N = 1.0, gc ** (2 * m), 1.0
    for _ in range(400):                                 # разрушение = восстановление
        N += 0.1 * (km * (1 - N) - kb * 2.0 ** (2 * m) * N) / (km + kb * 2.0 ** (2 * m))
    assert N == pytest.approx(fl.contacts(2.0, gc, m), rel=1e-6)
    loss = fl.kraus_loss(g, 1.2, gc, m)
    assert g[loss.argmax()] == pytest.approx(gc, rel=0.01) and loss.max() == pytest.approx(1.2)
    assert fl.kraus_storage(gc, 10, 2, gc, m) == pytest.approx(6)


def test_mullins():
    lam = np.linspace(1, 2, 50)
    s = fl.softened_stress(lam, 2.0, C, *OR)
    virgin = yeoh(lam, "UT", *C)
    assert s[-1] == pytest.approx(virgin[-1]) and np.all(s[1:-1] < virgin[1:-1])
    assert fl.softened_stress(2.5, 2.0, C, *OR) == pytest.approx(yeoh(2.5, "UT", *C))
    # энергия: ∫σdλ по первичной кривой равна W
    x = np.linspace(1, 2, 4001)
    y = yeoh(x, "UT", *C)
    assert np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)) == pytest.approx(fl.yeoh_energy(2.0, C), rel=1e-5)
