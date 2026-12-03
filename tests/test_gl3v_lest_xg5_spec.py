"""Лестница XG5: состав ступеней, ключ сложности и порядок по карточке, пороги = `upr8/spec.py`, ворота = 0,97 × цель, граница 2025, нет чтения закрытых областей."""
from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from models_v2.gl3v.lest_xg5 import series as SR, spec as S
from models_v2.gl3v.upr8 import spec as U

PKG = Path(S.__file__).parent
CARD = S.CARD.read_text(encoding="utf-8")


def test_order_equals_card_order():
    want = [f"{s}·{v}" for s in ("XL3", "XL4", "XL5", "XL6", "I4", "I5") for v in ("К0", "К1")]
    assert [f"{s}·{v}" for s, v in S.ladder()] == want
    line = re.search(r"Порядок по ключу \(n, L, E, период, κ\): (.+)\.", CARD).group(1).replace(" < ", ",").replace("UPR8.XG5.", "")
    assert line.split(",") == want


def test_key_values_equal_card_table():
    """n, L, E, период — как в таблице карточки (XL3: 4/200/3/2; XL5: 9 оценок; XL6: 15; I4, I5: 30)."""
    k = {s: S.key(S.STEPS[s], 0) for s in S.STEPS}
    assert k["XL3"][:3] == (4, 200, 3) and k["XL4"][:3] == (4, 400, 3) and k["XL5"][:3] == (4, 400, 9) and k["XL6"][:3] == (4, 400, 15)
    assert k["I4"][:3] == (4, 400, 30) and k["I5"][:3] == (5, 400, 30)
    assert k["XL1"][0] == 1 and k["XL2"][0] == 3


def test_mutation_key_changes_order_and_is_caught():
    """Мутанты ключа (число входов или число оценок взяты с обратным знаком) дают порядок, не равный карточке: тест порядка их ловит."""
    card = [s for s, _ in S.ladder()][::2]
    for neg in (0, 2):
        mut = sorted(S.ORDER_CARD, key=lambda s: tuple(-x if i == neg else x for i, x in enumerate(S.key(S.STEPS[s], 0)[:3])))
        assert mut != card


def test_controls_without_jump_not_in_ladder():
    assert {s for s, _ in S.ladder()} == set(S.ORDER_CARD)
    assert not S.STEPS["XL1"].has_jump and not S.STEPS["XL2"].has_jump
    assert all(S.STEPS[s].has_jump for s in S.ORDER_CARD)


def test_fourteen_pairs_cyrillic_k_and_prefix():
    ids = S.reg_ids()
    assert len(ids) == 14 == len(set(ids)) and all(i.startswith("LAD.XG5.") for i in ids)
    assert all(i.endswith(("К0", "К1")) for i in ids)  # кириллическая К, как в карточке
    assert {i for i in ids if "I4" in i or "I5" in i} == {"LAD.XG5.I4.К0", "LAD.XG5.I5.К0"}


def test_thresholds_equal_upr8_and_card():
    assert (S.LIM_PCT, S.MIN_TICKERS, S.MIN_YEARS, S.GATE_WINDOW) == (U.LIM_PCT, U.MIN_TICKERS, U.MIN_YEARS, U.GATE_WINDOW) == (1.0, 14, 4, "2020-02…04")
    assert S.CRISIS["2020-02…04"] == ("2020-02-01", "2020-04-30")
    assert S.target() == 0.93 and S.gate() == 0.9021
    assert "0,9021" in CARD and "= 0,97 × цель 0,930" in CARD
    assert re.search(r"LIM_PCT = 1\.0", CARD) and "14, 4" in CARD


def test_gate_is_inclusive_value_of_card():
    assert S.gate() >= 0.9021 and S.gate() < 0.90211


def test_years_guard_refuses_2026_and_before_2017():
    SR.check_years(range(2017, 2026))
    for bad in ((2026,), (2025, 2026), (2016,)):
        with pytest.raises(ValueError):
            SR.check_years(bad)


def test_no_closed_areas_in_package_source():
    """Пакет не обращается к закрытым областям: выборка 2026, прямые выгрузки, замок теста, секреты."""
    tokens = ["data/" + "fwd", "OT" + "L", "test_" + "locked", "." + "env", "sc" + "ripts/gl3v_check", "--" + "freeze", "FIX_" + "h"]
    for p in PKG.glob("*.py"):
        src = p.read_text(encoding="utf-8")
        assert not [t for t in tokens if t in src], (p.name, [t for t in tokens if t in src])


def test_dataclass_frozen_spec():
    with pytest.raises(dataclasses.FrozenInstanceError):
        S.STEPS["XL3"].cap = 5  # type: ignore[misc]


def test_file_sizes():
    for p in PKG.glob("*.py"):
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 500, p.name
