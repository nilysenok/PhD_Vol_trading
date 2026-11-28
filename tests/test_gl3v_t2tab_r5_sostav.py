"""Р5-TAB2, таблица 2.1: архивный состав 17 и сверка со списками docx, блока, слайда 24, презентаций; пустые ячейки — «нет источника»."""
from __future__ import annotations

import csv

import pytest

from models_v2.gl3v.t2tab import src, t_sostav

OUT = src.OUT
ARCH = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")


def _csv(name: str) -> list:
    with open(OUT / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _sos(extra=(), drop=()):
    """Мини-таблица SOSTAV: архив 17 + `extra` бумаг; список «слайд» = архив − drop + extra; прочие списки = архив."""
    cols = [c for c, _ in t_sostav.LISTS] + [t_sostav.ARCH_COL]
    rows = {}
    for t in list(ARCH) + list(extra):
        r = {"ticker": t, **{c: ("да" if t in ARCH else "нет") for c in cols}}
        r["A03_blok_sl24"] = "да" if (t in ARCH and t not in drop) or t in extra else "нет"
        r[t_sostav.ARCH_COL] = "да" if t in ARCH else "нет"
        rows[t] = r
    return rows


def test_known_answer_slide_differs_by_three_on_synthetic_lists():
    rows = {r["source"]: r for r in t_sostav.sverka(_sos(extra=("GAZP", "ROSN", "GMKN"), drop=("IRAO", "OGKB", "LSRG")), ARCH)}
    s = rows["слайд 24 (блок Ж-314 п. 6.2)"]
    assert (s["n"], s["common_with_archive"], s["not_in_archive"], s["archive_not_in_source"]) == (17, 14, "GAZP, GMKN, ROSN", "IRAO, LSRG, OGKB")
    assert s["verdict"] == "расхождение с архивом"
    assert rows["блок Ж-314 п. 6.1 («табл. 2.1»)"]["verdict"] == "совпадает с архивом"


def test_real_table_slide24_and_docx_known_answer():
    rows = {r["source"]: r for r in _csv("2_1_sostav.csv")}
    s, d = rows["слайд 24 (блок Ж-314 п. 6.2)"], rows["docx правки_5, табл. 2.1 (P346/T11)"]
    assert (s["not_in_archive"], s["archive_not_in_source"]) == ("GAZP, GMKN, ROSN", "IRAO, LSRG, OGKB")
    assert d["common_with_archive"] == "10" and d["not_in_archive"].count(",") == 6 and d["archive_not_in_source"].count(",") == 6
    assert rows["архивный состав (расчёты, ряды FIX)"]["n"] == "17"
    assert rows["презентация v8, слайд 5 («исключены»)"]["verdict"].endswith("противоречит расчётам")


def test_real_per_ticker_flags_and_no_source_marks():
    t = {r["ticker"]: r for r in _csv("2_1_vyborka.csv")}
    assert (t["IRAO"]["in_slide24"], t["IRAO"]["in_docx"], t["IRAO"]["archive_17"]) == ("нет", "да", "да")
    assert (t["GAZP"]["in_slide24"], t["GAZP"]["archive_17"], t["GAZP"]["company_fact"]) == ("да", "нет", "не входит в архивный состав")
    assert t["AFLT"]["company_docx"].startswith("нет источника") and t["SBER"]["company_docx"] == "Сбербанк"
    assert not [r for r in t.values() if r["company_docx"] == "" or r["sector_docx"] == ""]
    assert [r["ticker"] for r in t.values() if r["archive_17"] == "да"] == sorted(ARCH)


def test_mutation_archive_changed_in_fix_column_is_caught():
    sos = _sos()
    assert t_sostav.check_archive(sos, ARCH) == []
    sos["SBER"][t_sostav.ARCH_COL] = "нет"  # подмена: бумага выпала из рядов FIX
    assert t_sostav.check_archive(sos, ARCH)
    with pytest.raises(KeyError):
        t_sostav.check_archive({"AFLT": {}}, ARCH)  # нет столбца состава — не молчит


def test_mutation_slide_list_equal_archive_changes_verdict():
    ok = {r["source"]: r for r in t_sostav.sverka(_sos(), ARCH)}
    mut = {r["source"]: r for r in t_sostav.sverka(_sos(extra=("GAZP",), drop=("IRAO",)), ARCH)}
    name = "слайд 24 (блок Ж-314 п. 6.2)"
    assert ok[name]["verdict"] == "совпадает с архивом" and mut[name]["verdict"] == "расхождение с архивом"
