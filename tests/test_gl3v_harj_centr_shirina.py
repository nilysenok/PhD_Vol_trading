"""HARJ-CENTR, К6: таблицы выходов круга не шире 60 знаков и при длинных именах клеток (шесть лагов: `K15.L6250.J1-5-6-8-10-12.W62.U125`).
Правило: если хотя бы одна строка таблицы шире 60 знаков — в таблице вместо имени номер, под таблицей список «номер — имя клетки»; когда всё помещается, вывод побайтно прежний (тексты кругов 12–14 не меняются).
Мутант: без переноса в список (прежняя `table` с `assert`) — на длинном имени падает или даёт строку шире 60."""
from __future__ import annotations

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_vyhody as VY

LONG = "K15.L6250.J1-5-6-8-10-12.W62.U125"
SHORT = "K14.L6250.J5-10.W58.U150"


def old_table(head: list, rows: list, ic=None) -> list:
    """Прежняя `table` (до К6): без номеров и списка."""
    L = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]
    assert all(len(x) <= 60 for x in L), "таблица шире 60 знаков"
    return L


def table_lines(L: list) -> list:
    return [x for x in L if x.startswith("|")]


def check_wide(table_fn) -> None:
    """Общая проверка: длинные имена — ни одной табличной строки шире 60, список «номер — имя» полный и по порядку."""
    names = [LONG, "K15.L6250.J1-5-6-8-10-12.W62.U150", SHORT]
    L = table_fn(["id", "F1", "F5", "F22"], [[n, "-10,51", "-11,41", "10,16"] for n in names], 0)
    assert all(len(x) <= 60 for x in table_lines(L))
    assert L[-3:] == [f"{i + 1} — {n}" for i, n in enumerate(names)]
    assert not any(n in x for n in names for x in table_lines(L))


def test_long_names_use_numbers_and_list():
    check_wide(VY.table)
    L = VY.table(["id", "F1", "F5", "F22"], [[LONG, "-10,51", "-11,41", "10,16"], [SHORT, "0,10", "0,20", "0,30"]], 0)
    assert L[0] == "| № | F1 | F5 | F22 |" and L[1] == "|---|---|---|---|" and L[2] == "| 1 | -10,51 | -11,41 | 10,16 |" and L[3] == "| 2 | 0,10 | 0,20 | 0,30 |"
    assert L[4] == "" and L[5] == f"1 — {LONG}" and L[6] == f"2 — {SHORT}"


def test_mutant_without_list_is_caught():
    with pytest.raises(AssertionError):
        check_wide(old_table)  # прежняя функция: на длинном имени «таблица шире 60 знаков»

    def no_list(head, rows, ic=None):  # мутант: номера есть, списка под таблицей нет
        return VY.table(head, rows, ic)[: len(rows) + 2]

    with pytest.raises(AssertionError):
        check_wide(no_list)

    def no_numbers(head, rows, ic=None):  # мутант: без таблицы-замены — строки как есть (шире 60)
        return VY._lines(head, rows)

    with pytest.raises(AssertionError):
        check_wide(no_numbers)


def test_rank_column_is_the_number():
    rows = [[str(i + 1), n, "12,43", "12,43", "нет"] for i, n in enumerate([LONG, SHORT])]
    L = VY.table(["#", "id", "D, %", "D_Б, %", "пл."], rows, 1)
    assert L[0] == "| # | D, % | D_Б, % | пл. |" and L[2] == "| 1 | 12,43 | 12,43 | нет |"
    assert L[-2:] == [f"1 — {LONG}", f"2 — {SHORT}"]
    assert all(len(x) <= 60 for x in table_lines(L))


@pytest.mark.parametrize("ic", [0, 1])
def test_short_names_output_is_bytewise_old(ic):
    head = ["id", "F1", "F5", "F22"] if ic == 0 else ["#", "id", "F1", "F5"]
    rows = [[SHORT, "0,51", "-1,41", "0,16"], ["K13.L6250.J2-5-10.W58.U150", "0,31", "-0,91", "1,38"]] if ic == 0 else [["1", SHORT, "0,51", "-1,41"], ["2", "K13.L6250.J2-5-10.W58.U150", "0,31", "-0,91"]]
    assert VY.table(head, rows, ic) == old_table(head, rows)


def test_no_name_column_still_asserts():
    with pytest.raises(AssertionError):
        VY.table(["x" * 30, "y" * 31], [["1", "2"]])  # шапка без имени клетки шире 60 — не прячется


def synth(ids: list) -> pd.DataFrame:
    rows = []
    for i, cid in enumerate(ids):
        r = {"id": cid, "krug": 15, "forma": 0.625, "lagi": cid.split(".")[2][1:], "okno_mes": 62, "k_up": 1.25, "planka": "нет", "D_%": 13.0 + i, "D_B_%": 13.0 + i}
        r |= {f"otkl_full_h{h}_%": 10.5 + i for h in (1, 5, 22)} | {f"otkl_test2019_h{h}_%": -11.0 - i for h in (1, 5, 22)}
        rows.append(r)
    return pd.DataFrame(rows)


def test_rezultat_with_long_names_has_no_wide_table_line():
    ids = [LONG, "K15.L6250.J1-2-5-6-8-12.W62.U125", "K15.L6250.J1-5-6-8-10-12.W62.U110"]
    text = VY.rezultat_md(15, synth(ids), {}, {"krugi": {}, "nachalo": {"full": 330, "t2019": 207}})
    wide = [x for x in text.splitlines() if x.startswith("|") and len(x) > 60]
    assert not wide and text.count(f"1 — {LONG}") == 3  # по одному списку под каждой из трёх таблиц
