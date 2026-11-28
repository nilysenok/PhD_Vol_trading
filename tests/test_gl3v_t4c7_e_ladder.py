"""Р5-C7E: лестница цикла 7 (`t4c7/ladder.py`) — перечень пар по карточкам, рецепты, пометки мощности, размеры файлов."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from models_v2.gl3v.t4c7 import ladder as LD

PKG = Path(LD.__file__).parent
CARD = {  # перечни разд. 8 карточек, переписаны заново
    1: "B0, ANC, LIN, LINk, GBM, GBMp, F, C1k, C2k, D1H, GBM.nr, F.abl_ℓ, F.abl_ER, F.abl_CMP, F.abl_SUR, F.abl_ROB, F.abl_r, G",
    5: "B0, ANC, LIN, LINk, GBM, GBMp, F, C1k, C2k, GBM.nr, LIN.cp, F.abl_ℓ, F.abl_CMP5, F.abl_AGG5, F.abl_LEV, F.abl_r, G",
    22: "B0, ANC, LIN, LINk, F, C1k, C2k, F.abl_ℓ, F.abl_ER22, F.abl_ROB22, F.abl_CMP22, G",
}


@pytest.mark.parametrize("h,n", [(1, 18), (5, 17), (22, 12)])
def test_pairs_equal_card_lists(h, n):
    assert LD.ids(h) == CARD[h].split(", ") and len(LD.ids(h)) == len(set(LD.ids(h))) == n
    assert LD.registered(h) == [f"T4C7H{h}.{i}" for i in CARD[h].split(", ")]


def test_total_47_and_k1_deferred():
    allr = LD.all_registered()
    assert len(allr) == len(set(allr)) == 47
    assert not any(i.split(".", 1)[1] in LD.DEFERRED for i, _ in allr) and set(LD.DEFERRED) == {"K1", "K1p"}


@pytest.mark.parametrize("h", LD.HS)
def test_every_block_has_an_ablation_and_columns_cover_the_frame(h):
    names = LD.block_names(h)
    assert all(f"F.abl_{b}" in LD.ids(h) for b in names) and "F.abl_ℓ" in LD.ids(h)
    assert LD.cols(h, names) == list(range(sum(w for _, w in LD.BLOCKS[h]))) and LD.cols(h, ()) == []
    assert LD.cols(h, (names[-1],))[-1] == sum(w for _, w in LD.BLOCKS[h]) - 1


def test_card_complexity_numbers():
    assert [LD.n_params(h, "LIN") for h in LD.HS] == [7, 10, 4] and all(LD.n_params(h, "ANC") == 1 for h in LD.HS)
    assert LD.n_params(1, "GBM", 100) == 7 + 300 and LD.n_params(5, "GBM", 50) == 10 + 150


def test_recipes_match_cards():
    for h in LD.HS:
        allb = LD.block_names(h)
        assert LD.recipe(h, "ANC")["kind"] == "anc" and LD.recipe(h, "ANC")["blocks"] == ()
        assert LD.recipe(h, "LIN")["blocks"] == allb and LD.recipe(h, "LINk")["shift"] == "x" and LD.recipe(h, "LINk")["use_ell"]
        assert LD.recipe(h, "B0") is None and LD.recipe(h, "F") is None and LD.recipe(h, "G") is None and LD.recipe(h, "K1") is None
        c2 = LD.recipe(h, "C2k")
        assert c2["seeds"] == tuple(range(1, 20)) and c2["block_len"] == (66 if h == 22 else 22) and c2["blocks"] == allb      # к2 переставляет блоки x, не ℓ и не ядро
    assert LD.recipe(22, "GBM") is None                                                                                     # на h22 бустинга нет
    assert LD.recipe(1, "GBMp")["shift"] == "tree" and LD.recipe(1, "GBM.nr")["tree_drop"] == ("r",) and LD.recipe(5, "GBM.nr")["tree_drop"] == ("r",)
    d1h = LD.recipe(1, "D1H")
    assert d1h["blocks"] == ("ER",) and d1h["use_ell"] is False and LD.recipe(5, "LIN.cp")["blocks"] == ("CMP5",)
    assert LD.recipe(5, "F.abl_AGG5") == dict(kind="abl", drop="AGG5") and LD.recipe(1, "F.abl_ℓ")["drop"] == "ℓ"


def test_acceptance_rule_and_gate():
    assert LD.P_LIM == 0.10 and LD.CHAIN[1] == ("GBM", "LIN", "ANC") and LD.CHAIN[22] == ("LIN", "ANC")
    assert set(LD.RULES["GBM"]["better"]) == {"LIN", "ANC", "LINk", "GBMp"} and set(LD.RULES["LIN"]["better"]) == {"ANC", "LINk"} and LD.RULES["ANC"]["better"] == ()
    assert LD.GATE == {1: "B0", 5: None, 22: "B0"} and LD.SHIFT == 252


def test_power_marks_before_the_run():
    assert all("недостаточна" in LD.power_of(22, i) and "(108)" in LD.power_of(22, i) for i in LD.ids(22))
    assert "заведомо недостаточна" in LD.power_of(22, "F") and LD.power_of(1, "ANC").endswith("достаточна") and "на грани" in LD.power_of(1, "F")
    assert "LIN к F⁰ (ворота)" in LD.power_of(5, "LIN") and "LIN к ANC" in LD.power_of(5, "LIN") and "недостаточна" in LD.power_of(5, "GBM")
    assert LD.power_of(1, "LINk") == "" and all(LD.note_of(h, i).startswith(LD.status_of(h, i)) for h in LD.HS for i in LD.ids(h))
    assert {(h, i) for h, i in LD.POWER} <= {(h, i) for h in LD.HS for i in LD.ids(h)}


def test_status_and_roles():
    assert LD.status_of(1, "ANC") == "исполняется" and LD.status_of(1, "F").startswith("условная") and LD.status_of(1, "F.abl_ER").startswith("диагностика")
    assert LD.role_of("D1H") == "diag" and LD.role_of("GBM") == "step" and LD.role_of("LINk") == "ctl" and set(LD.RUNS) <= set(LD.ids(1))


def test_sizes_files_200_lines_functions_40():
    for name in ("walk", "ladder", "reg"):
        src = (PKG / f"{name}.py").read_text(encoding="utf-8")
        assert len(src.splitlines()) <= 200, name
        for n in ast.walk(ast.parse(src)):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert n.end_lineno - n.lineno + 1 <= 40, (name, n.name)
