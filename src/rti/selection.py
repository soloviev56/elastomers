"""Выбор эластомера: классификация ASTM D2000 / SAE J200.

Тип (буква 1) — температура старения 70 ч, при которой изменения прочности,
удлинения и твёрдости остаются в допусках (табл. 1 стандарта); класс
(буква 2) — наибольшее объёмное набухание в масле ASTM № 3 (IRM 903),
70 ч при температуре типа, но не выше 150 °C (табл. 2). Приложение X1
(табл. X1.1) — каучуки, которыми обычно достигаются сочетания тип/класс.
Источник: ASTM D2000 (табл. сверены по изданию D2000-01; действующее —
D2000-18, переутв. 2024), Standard Classification System for Rubber
Products in Automotive Applications.
"""
from __future__ import annotations

# табл. 1: тип → температура испытания, °C
D2000_TYPE = {"A": 70, "B": 100, "C": 125, "D": 150, "E": 175,
              "F": 200, "G": 225, "H": 250, "J": 275, "K": 300}
# табл. 2: класс → наибольшее набухание, %; None — требований нет
D2000_CLASS = {"A": None, "B": 140, "C": 120, "D": 100, "E": 80,
               "F": 60, "G": 40, "H": 30, "J": 20, "K": 10}
# табл. X1.1 (сокращения по ASTM D1418)
D2000_X1 = {
    "AA": ("NR", "SBR", "IIR", "EPDM", "BR", "IR"), "AK": ("T",),
    "BA": ("EPDM", "IIR"), "BC": ("CR",), "BE": ("CR",), "BF": ("NBR",),
    "BG": ("NBR", "AU/EU"), "BK": ("NBR",), "CA": ("EPDM",), "CE": ("CSM",),
    "CH": ("NBR", "ECO"), "DA": ("EPDM",), "DE": ("CM", "CSM"), "DF": ("ACM",),
    "DH": ("ACM", "HNBR"), "EE": ("AEM",), "EH": ("ACM",), "EK": ("FZ",),
    "FC": ("VMQ",), "FE": ("VMQ",), "FK": ("FVMQ",), "GE": ("VMQ",),
    "HK": ("FKM",), "KK": ("FFKM",),
}


def decode(designation: str):
    """'HK' → (250, 10): температура типа, °C, и наибольшее набухание, %."""
    t, c = designation.upper()
    return D2000_TYPE[t], D2000_CLASS[c]


def meets(designation: str, T_min: float, swell_max: float | None) -> bool:
    """Удовлетворяет ли материал с обозначением `designation` требованиям:
    температура типа не ниже T_min и набухание не выше swell_max
    (None — масло не важно)."""
    T, s = decode(designation)
    if T < T_min:
        return False
    if swell_max is None:
        return True
    return s is not None and s <= swell_max


def candidates(T_min: float, swell_max: float | None):
    """Каучуки из табл. X1.1, обозначения которых удовлетворяют требованиям:
    словарь {каучук: [обозначения]}."""
    out: dict[str, list[str]] = {}
    for des, polymers in D2000_X1.items():
        if meets(des, T_min, swell_max):
            for p in polymers:
                out.setdefault(p, []).append(des)
    return out
