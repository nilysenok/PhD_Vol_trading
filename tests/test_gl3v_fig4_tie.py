"""Р4-FIG: числа CSV рисунка равны ячейкам TAB_ITOG_* (реальные файлы) и известный ответ на синтетических таблицах."""
from __future__ import annotations

from pathlib import Path

import pytest

from models_v2.gl3v.fig4 import spec, src, tie

FIG = Path(__file__).resolve().parents[1] / "docs/otchety/gl3v/FIG"
TABLES = ("3.1", "3.2", "3.5", "3.6")


@pytest.fixture(scope="module")
def tabs():
    return {t: src.tab_rows(t) for t in TABLES}


@pytest.fixture(scope="module")
def disk():
    return {f.num: tie.read_csv(FIG / f"{f.stem}.csv") for f in spec.FIGS}


def test_real_csv_numbers_equal_tab_itog_cells(disk, tabs):
    assert tie.problems(spec.FIGS, disk, tabs) == []


def test_nine_figures_have_png_and_csv():
    for f in spec.FIGS:
        assert (FIG / f"{f.stem}.png").stat().st_size > 5000 and (FIG / f"{f.stem}.csv").exists()


def test_hybrid_h5_h22_same_version_as_table_3_6(disk, tabs):
    for num, h in (("3.8", 5), ("3.9", 22)):
        v = {r["версия"] for r in disk[num] if r["ряд"] == "Гибрид"}
        expl = [r["объяснение"] for r in tabs["3.6"] if r["строка"] == "Гибрид" and r["столбец"] == f"H = {h}"][0]
        assert len(v) == 1 and v.pop() in expl
        full = {r["полная_М17_табл_3.6"] for r in disk[num] if r["ряд"] == "Гибрид"}
        assert full == {src.num([r["итоговый"] for r in tabs["3.6"] if r["строка"] == "Гибрид" and r["столбец"] == f"H = {h}"][0])}


def test_known_answer_on_synthetic_tables():
    """Таблицы с известными числами: категория = среднее членов; ячейка таблицы 3.1 даёт значение пары."""
    head = {"таблица": "3.1", "оригинал": "", "воспроизведённый": "", "исправленный": "", "статус": "", "источник": "", "агрегация": "",
            "n": "", "объяснение": ""}
    t31 = [dict(head, строка="H=1", столбец=m, итоговый=v, воспроизведённый=v) for m, v in (("HAR-J", "0.300000"), ("GJR-GARCH", "0.500000"))]
    t35 = [dict(head, таблица="3.5", строка=m, столбец="H = 1", итоговый=v, воспроизведённый=v)
           for m, v in (("HAR-J", "0.300000"), ("GJR-GARCH", "0.500000"), ("XGBoost", "0.200000"), ("LightGBM", "0.400000"))]
    tabs = {"3.1": t31, "3.5": t35}
    fig_pair, fig_cat = spec.FIGS[0], spec.FIGS[4]
    row = {"x": 1, "итоговая": 0.3, "воспроизведённая": 0.3}
    assert tie._expected(fig_pair, dict(row, ряд="HAR-J"), tabs, "итоговый") == pytest.approx(0.3)
    assert tie._expected(fig_cat, dict(row, ряд="Бустинг"), tabs, "итоговый") == pytest.approx(0.3)  # (0,2 + 0,4) / 2
    assert tie._expected(fig_cat, dict(row, ряд="Классическая"), tabs, "итоговый") == pytest.approx(0.4)
    assert tie._expected(fig_cat, dict(row, ряд="Гибридная"), {"3.5": [dict(t35[0], строка="Гибрид", итоговый="")]}, "итоговый") is None
