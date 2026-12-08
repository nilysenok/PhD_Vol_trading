"""Тесты листа ЗК-Л4, дефект 5: целые числа в `VYHODNYE.csv` (число бумаг, строк, строк года) пишутся целыми, а не «17.000000».
Причина: в строках `tip=data` нет сводки года, в строках `tip=god` нет числа бумаг; пустое место в целом столбце делает его вещественным (NaN), и `float_format="%.6f"` пишет «17.000000»."""
from __future__ import annotations

import csv
import io

import pandas as pd

from models_v2.gl3v.xgbtik import st42_vyh_tabl as T
from models_v2.gl3v.xgbtik.consts import DOC

INT_COLS = ("god", "bumag", "dat", "strok", "strok_goda")


def synthetic() -> dict:
    table = pd.DataFrame({"god": [2018, 2025], "data": pd.to_datetime(["2018-04-28", "2025-03-08"]), "den": ["суббота", "суббота"], "bumag": [17, 2], "pometka": ["рабочая суббота (перенос)", "торги выходного дня"]})
    years = pd.DataFrame({"god": [2018, 2025], "dat": [1, 1], "strok": [17, 2], "strok_goda": [4318, 5383], "dolya_pct": [0.39, 0.04]})
    return {"table": table, "years": years, "version": {h: {"stupen": "S", "forma": "F"} for h in (1, 5, 22)}, "shas": {}}


def rows_of(text: str) -> list:
    return list(csv.DictReader(io.StringIO("".join(ln for ln in text.splitlines(True) if not ln.startswith("#"))), delimiter=";"))


def test_integer_columns_have_no_decimal_point_in_both_row_kinds():
    rs = rows_of(T.render_csv(synthetic()))
    assert len(rs) == 4
    for r in rs:
        for c in INT_COLS:
            assert r[c] == "" or r[c].isdigit(), (r["tip"], c, r[c])
    assert [r["bumag"] for r in rs] == ["17", "2", "", ""] and [r["strok_goda"] for r in rs] == ["", "", "4318", "5383"]
    assert rs[2]["dolya_pct"] == "0.390000"  # доля — вещественное, шесть знаков, как раньше


def test_mutant_float_column_would_be_caught():
    bad = T.render_csv(synthetic()).replace(";17;", ";17.000000;", 1)
    assert any("." in r["bumag"] for r in rows_of(bad))


def test_csv_in_repository_has_integer_columns():
    rs = rows_of((DOC / "zakrytie/VYHODNYE.csv").read_text(encoding="utf-8"))
    assert len(rs) == 72 + 9
    for r in rs:
        for c in INT_COLS:
            assert r[c] == "" or r[c].isdigit(), (r["tip"], c, r[c])
    assert sum(int(r["bumag"]) for r in rs if r["tip"] == "data") == 1201
