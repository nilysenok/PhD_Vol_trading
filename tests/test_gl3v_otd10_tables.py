"""Р7-OTD10: таблица сложности (б) — одно определение признаков и параметров, Парето, гибрид строками; значимость (г) — окно 2022–2025 по имени столбца.

Мутанты: у HAR-J признаков = число входов манифеста (старое определение); GJR без параметров («нет файла модели»); гибрид не строками; Парето по старым числам; нет столбцов 2022 — отчёт падает.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.otd import harj, sloz, znach  # noqa: E402
from models_v2.gl3v.otd.src import P, OtdError, Src  # noqa: E402


@pytest.fixture(scope="module")
def sec():
    return sloz.build(Src(ROOT), 10)


def by(sec, model, h, ver):
    got = [r for r in sec.rows if r[0] == model and r[1] == str(h) and r[2] == ver]
    assert len(got) >= 1, (model, h, ver)
    return got[0]


def test_one_definition_features_and_params_known_answers(sec):
    c = sec.cols
    assert [by(sec, "HAR-J", 1, "T1-FULL-FINAL")[c.index(k)] for k in ("Признаков", "Параметров")] == ["8", "25"]  # не n_inputs = 25 / 25
    nin = next(v["n_inputs"] for v in json.loads((ROOT / "docs/otchety/gl3v/FIX/FIX_h1.json").read_text(encoding="utf-8"))["versions"] if v["series_id"] == "T1S5.h1.Z.K1E1")  # R13: мера параметров — входы манифеста
    assert [by(sec, "HAR-J", 1, "T1S5.h1.Z.K1E1")[c.index(k)] for k in ("Признаков", "Параметров")] == ["3", str(int(nin))]
    for h in (1, 5, 22):
        assert by(sec, "GJR-GARCH", h, "M7-GJRZ")[c.index("Параметров")] == "4"  # параметры GJR — из закрытого источника
    assert by(sec, "LSTM", 5, "M7-LSTM")[c.index("Параметров")] == "55617"


def test_no_model_file_stub_and_hybrid_rows_present(sec):
    i, j = sec.cols.index("Признаков"), sec.cols.index("Параметров")
    assert all(r[i].isdigit() or r[i] == "—" for r in sec.rows) and all(r[j].isdigit() or r[j] == "—" for r in sec.rows)  # в числовых столбцах заглушки нет
    hy = [r for r in sec.rows if r[0] == "Гибрид"]
    assert sorted(r[1] for r in hy) == ["1", "22", "5"] and all(r[2].startswith("T4C") for r in hy)


def test_b_agrees_with_d_on_every_common_harj_version(sec):
    d = harj.build(Src(ROOT)).sections[0]
    dd = {(r[0], r[1]): (r[5], r[6]) for r in d.rows}
    checked = 0
    for r in sec.rows:
        if r[0] == "HAR-J" and (r[2], r[1]) in dd:
            assert (r[sec.cols.index("Признаков")], r[sec.cols.index("Параметров")]) == dd[(r[2], r[1])], r[:3]
            checked += 1
    assert checked >= 5  # (б) и (д): одно определение признаков и параметров на весь отчёт


def test_pareto_known_answer_and_controls_outside():
    mk = lambda i, q, p, ctl=False: {"id": i, "h": "1", "model": "M", "q": q, "params": p, "feat": p, "ctl": ctl}  # noqa: E731
    items = [mk("A", 0.30, 5), mk("B", 0.29, 10), mk("C", 0.31, 20), mk("K", 0.20, 1, True), mk("N", 0.4, None)]
    sloz.pareto(items)
    assert [i["par"] for i in items] == ["да", "да", "нет", "контроль HAR-RV: вне границы (101)", "нет числа параметров"]
    assert items[2]["fea"] == "нет"  # контроль с меньшим числом параметров не доминирует


def test_time_conditions_column_and_not_measured_is_explicit(sec):
    i = sec.cols.index("Условия измерения времени")
    assert all(r[i] for r in sec.rows)
    assert by(sec, "HAR-J", 1, "T1S5.h1.Z.K1E1")[sec.cols.index("Время обучения, с")] == sloz.NOT_MEASURED


COLS = ["Окно", "h", "Семейство", "Гипотеза", "Канал гибрида", "База", "М17 гибрида", "М17 базы", "Δ, % (плюс — гибрид лучше)", "DM (HLN)", "p (односторонний)", "p Холма",
        "p бутстрапа с Холмом", "m семейства", "Статус"]


def zrow(win, h, fam, hyp, base, m17b, *tail):
    return [win, h, fam, hyp, "T4", base, "0,3606", m17b, "4,0", "2,0", "0,01", "0,05", "0,1", "9", "подтверждена"] + list(tail)


def write_znach(tmp: Path, header: list, rows: list) -> Src:
    p = tmp / P / "STAT/R10_ZNACH.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(",".join(f'"{c}"' for c in r) for r in [header] + rows) + "\n", encoding="utf-8")
    return Src(tmp)


MAIN, REC = "точная (основное семейство, Холм m = число строк)", "рекомендованная простая (отдельное семейство)"


def test_znach_without_2022_columns_prints_not_computed_and_does_not_fail(tmp_path):
    s = write_znach(tmp_path, COLS, [zrow("full", "1", MAIN, "H1.4", "A", "0,3800"), zrow("dev", "1", MAIN, "H1.4", "A", "0,3900")])
    sec = znach.section(s, 10)
    assert len(sec.rows) == 1 and sec.cols[-4:-1] == znach.FALLBACK
    assert sec.rows[0][-4:-1] == [znach.NO] * 3


def test_znach_reads_2022_columns_by_name(tmp_path):
    ext = ["М17 гибрида, 2022–2025", "М17 базы, 2022–2025", "Δ, %, 2022–2025", "p, 2022–2025", "p Холма, 2022–2025"]  # имена столбцов `stat.r10_znach` (Р7-FX4)
    s = write_znach(tmp_path, COLS + ext, [zrow("full", "1", MAIN, "H1.4", "A", "0,3800", "0,35", "0,37", "1,5", "0,02", "0,07")])
    sec = znach.section(s, 10)
    assert sec.cols[len(znach.BASE):-1] == ext and sec.rows[0][len(znach.BASE):-1] == ["0,35", "0,37", "1,5", "0,02", "0,07"]


def test_znach_reads_2022_window_rows_and_strongest_base_is_marked(tmp_path):
    rows = [zrow("full", "1", MAIN, "H1.4", "A", "0,3800"), zrow("full", "1", REC, "H1.5r", "B", "0,3700"), zrow("2022–2025", "1", REC, "H1.5r", "B", "0,3700"),
            zrow("full", "1", "справочное: GJR / LSTM / GRU (отдельный Холм)", "H1.6", "G", "0,3000")]
    sec = znach.section(write_znach(tmp_path, COLS, rows), 10)
    got = {r[4]: (r[-4:-1], r[-1]) for r in sec.rows}
    assert got["B"][0] == ["4,0", "0,01", "0,05"] and got["A"][0] == [znach.NO] * 3  # окно присоединено по ключу, нет строки — «не посчитано»
    assert got["B"][1] == "да" and got["A"][1] == "" and got["G"][1] == ""  # наименьшая М17 среди основного и рекомендованного; справочное — вне


def test_znach_without_full_rows_is_refused(tmp_path):
    with pytest.raises(OtdError):
        znach.section(write_znach(tmp_path, COLS, [zrow("dev", "1", MAIN, "H1.4", "A", "0,3800")]), 10)
