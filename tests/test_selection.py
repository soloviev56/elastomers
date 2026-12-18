from rti import selection as sel


def test_decode():
    assert sel.decode("HK") == (250, 10)
    assert sel.decode("ba") == (100, None)


def test_tables_monotonic():
    temps = list(sel.D2000_TYPE.values())
    assert temps == sorted(temps) and temps[0] == 70 and temps[-1] == 300
    swell = [v for v in sel.D2000_CLASS.values() if v is not None]
    assert swell == sorted(swell, reverse=True) and swell[0] == 140 and swell[-1] == 10


def test_meets_and_candidates():
    assert sel.meets("HK", 150, 30) and not sel.meets("BK", 150, 30)
    assert not sel.meets("DA", 150, 100)        # класс A — без требований к маслу
    assert sel.meets("DA", 150, None)
    c = sel.candidates(150, 30)
    assert set(c) == {"ACM", "HNBR", "FZ", "FVMQ", "FKM", "FFKM"}
