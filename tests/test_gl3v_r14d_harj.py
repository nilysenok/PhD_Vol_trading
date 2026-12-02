"""R14, правка после проверки (толкование (142)): рядом с гибридом основная строка HAR-J — точная версия, рекомендованная (простая) — отдельной строкой со статусом цели.
Мутант «основная строка HAR-J рядом с гибридом — простая» ловится в каждом месте: итог отчёта, «Одна клетка» SVOD и таблицы 3.6, таблицы 3.6 и 3.8, блоки В4–В6."""
import csv

import pytest

from models_v2.gl3v.cov import cells as C
from models_v2.gl3v.otd import itog, otchet
from models_v2.gl3v.otd.src import ROOT, Src
from models_v2.gl3v.svod import cur
from models_v2.gl3v.tab3 import blocks, calc, cell, chk, snap as S, spec, tabs_full
from models_v2.gl3v.tab3.readers import Inputs

OTCHET = ROOT / "docs/otchety/gl3v/OTCHET_R14.md"


@pytest.fixture(scope="module")
def inp():
    return Inputs()


@pytest.fixture(scope="module")
def snap():
    return S.read()


@pytest.fixture(scope="module")
def res(snap):
    return calc.all_h(snap)


# --- итог по целям отчёта ---------------------------------------------------------------------------------------------------------------------------------------
def test_report_goals_main_harj_is_exact_status_in_recommended_row():
    t = OTCHET.read_text(encoding="utf-8")
    src = Src(ROOT)
    assert itog.check_text(t) == [] and itog.harj_check(src, t, 14) == []
    ex = {h: itog.harj_rows(src)[h][0]["series_id"] for h in spec.HS}
    assert f"| HAR-J | 1 | {ex[1]} |" in t and f"| HAR-J | 5 | {ex[5]} |" in t
    assert "| HAR-J (простая) | 1 | UPR11.HJ1.R9 |" in t and "| HAR-J (простая) | 5 | UPR11.HJ5.S1 |" in t
    assert "## Итог: целей достигнуто 7 из 12" in t


def test_mutation_report_main_harj_row_is_simple_is_caught():
    t = OTCHET.read_text(encoding="utf-8")
    src = Src(ROOT)
    ex = itog.harj_rows(src)[1][0]["series_id"]
    mut = t.replace(f"| HAR-J | 1 | {ex} |", "| HAR-J | 1 | UPR11.HJ1.R9 |", 1)
    assert mut != t and (itog.harj_check(src, mut, 14) or itog.check_text(mut))
    old = "\n".join(ln.replace("| HAR-J (простая) |", "| HAR-J |") for ln in t.split("\n") if not ln.startswith("| HAR-J |") or "| — | — |" not in ln)  # прежняя раскладка: одна строка HAR-J — простая
    assert itog.harj_check(src, old, 14)


def test_report_text_step_h5_is_s1_not_c1():
    t = OTCHET.read_text(encoding="utf-8")
    assert "h5 — `UPR11.HJ5.S1` по (138): параметры 9 → 5, оценки за dev 45 → 15" in t and "`UPR11.HJ5.C1` по (138)" not in t


def test_closed_reports_rebuild_bitwise():
    for rel in (10, 11, 12, 13):
        assert otchet.check_report(ROOT, rel, True) == 0


# --- «Одна клетка»: SVOD и таблица 3.6 -------------------------------------------------------------------------------------------------------------------------
def _cells():
    mk = lambda h, rec, best: C.Cell(model="HAR-J", h=h, target=0.5, best=0.40, simple=None, rec=0.39, rec_id="x", s=None, status="", simp="", stat="", note="", achieved=True,
                                      confirmed=0, release=14, rec_label=rec, best_label=best, printed="0,5")
    return [mk(1, "R9, КЛ0", "FULL, КЛ1"), mk(22, "N1, КЛ0", "N1, КЛ0")]


def test_svod_one_cell_main_harj_is_exact_and_simple_row_has_status(monkeypatch):
    monkeypatch.setattr(cur.S, "rows", lambda cells, root=None: [{"модель": c.model, "h": c.h, "статус": "ст"} for c in cells])
    cells = _cells()
    tab = cur.rows(cells)
    assert cur.harj_problems(tab, cells) == [] and [r[0] for r in tab] == ["HAR-J", cur.HJ_SIMPLE, "HAR-J"]
    assert tab[0][3] == "FULL, КЛ1" and tab[0][7] == "—" and tab[1][3] == "R9, КЛ0" and tab[1][7] == "да" and tab[1][8] == "ст"
    monkeypatch.setattr(cur, "split_harj", lambda c: False)  # мутант: одна строка, текущая — простая
    assert cur.harj_problems(cur.rows(cells), cells)


def test_svod_written_has_simple_row():
    t = (ROOT / "docs/otchety/gl3v/SVOD/SVOD.md").read_text(encoding="utf-8")
    assert "| HAR-J (простая) | 1 | " in t and "| HAR-J (простая) | 5 | " in t and "| HAR-J (простая) | 22 | " not in t


def test_tab3_cell_main_harj_is_exact_and_mutation_is_caught(inp, snap):
    rows = cell.rows(inp, snap)
    assert cell.harj_problems(rows, snap) == []
    mut = [dict(r) for r in rows]
    for m in (r for r in mut if r["модель"] == "HAR-J"):
        simple = next((s for s in mut if s["модель"] == cell.HJ_SIMPLE and s["h"] == m["h"]), None)
        if simple:
            m["версия текущей"] = simple["версия текущей"]  # основная строка — простая версия
    assert cell.harj_problems(mut, snap)
    assert cell.harj_problems([r for r in rows if r["модель"] != cell.HJ_SIMPLE], snap)  # нет отдельной строки со статусом


# --- таблицы 3.6 и 3.8 ------------------------------------------------------------------------------------------------------------------------------------------
def test_t36_t38_main_harj_is_exact_and_mutations_are_caught(inp, res, snap):
    r36, r38 = tabs_full.t36(inp, res, snap), tabs_full.t38(inp, res, snap)
    assert chk.beside_exact_36(r36, res) == [] and chk.beside_exact_38(r38, res) == []
    assert not any("(точная)" in r["строка"] for r in r38)
    # мутант: в таблицах основная строка HAR-J — простая версия (число рекомендованной вместо точной)
    simple36 = {h: res[h]["rows"]["HAR-J"]["qlike_m17"] for h in spec.HS}
    bad36 = chk.beside_exact_36([dict(r, итоговый=simple36[int(r["столбец"].split("=")[1])]) if r["строка"] == "HAR-J" else r for r in r36], res)
    assert any("не точная версия" in b for b in bad36)
    bad38 = chk.beside_exact_38([dict(r, итоговый=res[1]["rows"]["HAR-J"]["qlike_m17"]) if (r["строка"], r["столбец"]) == ("QLIKE HAR-J", "h = 1 день") else r for r in r38], res)
    assert any("не точная версия" in b for b in bad38)
    assert chk.beside_exact_36([r for r in r36 if r["строка"] != spec.HJS], res) and chk.beside_exact_38([r for r in r38 if spec.HJS not in r["строка"]], res)  # нет отдельной строки простой


def test_written_tables_have_simple_rows_not_exact_suffix():
    tab = spec.TAB
    r36 = {(r["строка"], r["столбец"]) for r in csv.DictReader(open(tab / "TAB_ITOG_3.6.csv", encoding="utf-8"))}
    r38 = {(r["строка"], r["столбец"]) for r in csv.DictReader(open(tab / "TAB_ITOG_3.8.csv", encoding="utf-8"))}
    assert ("HAR-J (простая)", "H = 1") in r36 and ("HAR-J (простая)", "H = 5") in r36 and ("HAR-J (простая)", "H = 22") not in r36
    assert ("QLIKE HAR-J (простая)", "h = 1 день") in r38 and ("MAE (×10⁴) HAR-J (простая)", "h = 5 день") in r38 and ("QLIKE HAR-J (простая)", "h = 22 день") not in r38
    assert not any("(точная)" in a for a, _ in r38)


# --- блоки В4–В6 ------------------------------------------------------------------------------------------------------------------------------------------------
def test_blocks_main_harj_is_exact_and_mutation_is_caught(res):
    t = (spec.TAB / "TAB_ITOG_BLOCKS.md").read_text(encoding="utf-8")
    assert blocks.harj_problems(t, res) == []
    lines = t.split("\n")
    for n in ("В2", "В3", "В4", "В5", "В6"):  # мутант в каждой таблице: основной строки HAR-J (точной) нет — остаётся только рекомендованная
        at = next(k for k, ln in enumerate(lines) if ln.startswith(f"**{n}**"))
        i = next(k for k in range(at, at + 12) if lines[k].startswith("| HAR-J |"))
        assert any(n in b for b in blocks.harj_problems("\n".join(lines[:i] + lines[i + 1:]), res)), n
    assert blocks.harj_problems(t.replace(f"| {spec.HJR} |", "| HAR-J (иная) |"), res)
