"""Р5-T4C5R: окончательная лестница `ladder.py` ≡ раздел «правка кодера: окончательная лестница» в трёх карточках."""
import pytest

from models_v2.gl3v.t4c5 import ladder as LD
from models_v2.gl3v.t4c5 import reg as REG

MARK = "правка кодера: окончательная лестница"


def _section(h: int) -> str:
    t = REG.card(h).read_text(encoding="utf-8")
    assert MARK in t, f"в карточке h{h} нет раздела «{MARK}»"
    return t[t.index(MARK):]


def test_counts_and_no_deferred_ids():
    assert [len(LD.ids(h)) for h in LD.HS] == [13, 11, 16]
    for h in LD.HS:
        assert not set(LD.DEFERRED) & {i.split(".")[0] for i in LD.ids(h)}


@pytest.mark.parametrize("h", LD.HS)
def test_card_section_lists_every_registered_id_and_deferred(h):
    s = _section(h)
    for i in LD.ids(h):
        assert f"`{i}`" in s, f"id {i} не назван в разделе карточки h{h}"
    for d in LD.DEFERRED:
        if d != "K2" or h == 1:
            assert d in s, f"отложенная ступень {d} не названа в h{h}"


def test_slots_inputs_and_controls_match_cards():
    assert LD.SLOTS[22][1][1] == "prev" and LD.SLOTS[22][0][2] == ("Z1t", "Z1c") and LD.SLOTS[22][1][2] == ("Z2t",)
    assert LD.SLOTS[1][0][2] == ("M1o", "M1p") and LD.SLOTS[5][0][2] == ("M1wo", "M1wp")
    assert LD.controls(22)["L2c"] == ["L2s"] and LD.LAYERS[5] == ("L2c",), "на h5 Λ1 не применяется (КЛ1 уже включена)"


def test_power_flags_before_count():
    assert "недостаточна" in LD.power_flag("M1", 1) and "недостаточна" in LD.power_flag("M1w", 5)
    assert "недостаточна" in LD.power_flag("Z1", 22) and "недостаточна" in LD.power_flag("Z2", 22)
    assert "на грани" in LD.power_flag("L2c", 5), "верхняя граница ≥ MDE, нижняя ниже — «на грани»"
    assert "недостаточна" in LD.power_flag("L1", 22) and "оценки нет" in LD.power_flag("L1", 1)
    mutant = dict(LD.POWER)
    mutant[("M1", 1)] = (0.2, 2.0, 0.9)  # эффект выше MDE: пометка «недостаточна» обязана исчезнуть
    LD.POWER, orig = mutant, LD.POWER
    try:
        assert "недостаточна" not in LD.power_flag("M1", 1)
    finally:
        LD.POWER = orig
