"""Р4-FIG, мутации (mutations.md № 125, 138): рисунок не из ряда таблицы; гибрид 3.7–3.9 другой версии, чем в табл. 3.6; PNG от другого CSV."""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.fig4 import build, spec, src, tie

FIG = Path(__file__).resolve().parents[1] / "docs/otchety/gl3v/FIG"
TABLES = ("3.1", "3.2", "3.5", "3.6")


@pytest.fixture(scope="module")
def tabs():
    return {t: src.tab_rows(t) for t in TABLES}


@pytest.fixture()
def disk():
    return {f.num: tie.read_csv(FIG / f"{f.stem}.csv") for f in spec.FIGS}


def _first(rows, **kw):
    return next(r for r in rows if all(r[k] == v for k, v in kw.items()))


def test_honest_files_pass_baseline(disk, tabs):
    assert tie.problems(spec.FIGS, disk, tabs) == []


@pytest.mark.parametrize("num,kw,col", [("3.1", {"ряд": "GJR-GARCH"}, "итоговая"), ("3.4", {"ряд": "HAR-J", "x": 5}, "итоговая"),
                                         ("3.5", {"ряд": "Бустинг", "x": 22}, "итоговая"), ("3.6", {"ряд": "GRU", "x": 1}, "итоговая"),
                                         ("3.2", {"ряд": "HAR-J"}, "воспроизведённая"), ("3.7", {"ряд": "HAR-J", "x": 2022}, "итоговая"),
                                         ("3.9", {"ряд": "HAR-J", "x": 2020}, "итоговая")])
def test_mutation_figure_value_not_from_table_series_is_caught(disk, tabs, num, kw, col):
    """Рисунок «не из ряда таблицы»: значение сдвинуто на 0,001 — сверка с ячейкой таблицы обязана упасть."""
    d = copy.deepcopy(disk)
    _first(d[num], **kw)[col] += 0.001
    assert tie.problems(spec.FIGS, d, tabs)


def test_mutation_figure_takes_reproduced_instead_of_final_is_caught(disk, tabs):
    d = copy.deepcopy(disk)
    for r in d["3.7"]:
        if r["ряд"] == "HAR-J":
            r["итоговая"] = r["воспроизведённая"]  # «рисунок по старому ряду»
    assert any("табл. 3.2" in b for b in tie.problems(spec.FIGS, d, tabs))


@pytest.mark.parametrize("num,h", [("3.8", 5), ("3.9", 22)])
def test_mutation_hybrid_other_version_on_3_7_3_9_is_caught(disk, tabs, num, h):
    """Гибрид рисунка — другая версия (первоначальная стратегия V2/V6/V7 или ряд цикла 1): полная М17 и подпись версии не равны табл. 3.6."""
    d = copy.deepcopy(disk)
    for r in d[num]:
        if r["ряд"] == "Гибрид":
            r["версия"] = "t4_f (T4, цикл 1)"
    assert any("версия гибрида" in b for b in tie.problems(spec.FIGS, d, tabs))
    d = copy.deepcopy(disk)
    for r in d[num]:
        if r["ряд"] == "Гибрид":
            r["полная_М17_табл_3.6"] += 0.01
    assert any("полная М17" in b for b in tie.problems(spec.FIGS, d, tabs))


def test_mutation_hybrid_two_versions_in_one_figure_is_caught(disk, tabs):
    d = copy.deepcopy(disk)
    _first(d["3.8"], ряд="Гибрид", x=2020)["версия"] = "другая"
    assert any("версий 2" in b for b in tie.problems(spec.FIGS, d, tabs))


def test_mutation_png_from_other_csv_and_edited_csv_are_caught(tmp_path):
    """Файлы в копии каталога: правка CSV или подмена PNG ловится `problems` по имени файла."""
    for p in [*FIG.glob("FIG_ITOG_*"), FIG / "FIG_UTVERZHDENIYA.md"]:
        shutil.copy(p, tmp_path / p.name)
    assert build.problems(tmp_path) == []
    csv = tmp_path / "FIG_ITOG_3.1.csv"
    csv.write_text(csv.read_text(encoding="utf-8").replace("0.30", "0.31", 1), encoding="utf-8")
    assert any("FIG_ITOG_3.1.csv" in b for b in build.problems(tmp_path))
    shutil.copy(FIG / "FIG_ITOG_3.1.csv", csv)
    shutil.copy(FIG / "FIG_ITOG_3.2.png", tmp_path / "FIG_ITOG_3.1.png")
    assert any("FIG_ITOG_3.1.png" in b for b in build.problems(tmp_path))
