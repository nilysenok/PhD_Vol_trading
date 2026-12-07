"""Тесты таблицы гиперпараметров ИТ-Л4 (`GIPERPARAMETRY.{md,csv}`): значения из меты ячеек, 27 пар (h, якорь), проверка диапазонов таблицы 2.6 кодом (синтетика с известным ответом и значением вне диапазона),
точка сетки по файлу сетки, одинаковость значений у бумаг, слияние якорей с одинаковыми значениями. Ячейки синтетики — во временном каталоге."""
from __future__ import annotations

import csv
import io
import json

import pytest
import test_gl3v_xgbtik_st40_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import st40_src as S, st40_tabl as T
from models_v2.gl3v.xgbtik.consts import ANCHORS, HORIZONS, RANGES

P0 = {"max_depth": 3, "learning_rate": 0.01, "subsample": 0.7, "colsample_bytree": 0.5, "min_child_weight": 50.0, "reg_alpha": 1.0, "reg_lambda": 5.0}
VER = {h: {"stupen": "SYN", "forma": "T2a"} for h in HORIZONS}


def synth(tmp, over=None, odd_ticker=None):
    """Ячейки ступени SYN: все бумаги, якоря и горизонты; over[(h, год)] — подмена параметров, odd_ticker — бумага с другим max_depth."""
    d = tmp / "SYN"
    d.mkdir(parents=True)
    for h in HORIZONS:
        for y in ANCHORS:
            for t in data.TICKERS:
                p = {**P0, **((over or {}).get((h, y), {}))}
                if odd_ticker == (t, h, y):
                    p = {**p, "max_depth": 4}
                m = {"stage": "SYN", "ticker": t, "h": h, "year": y, "params": p, "n_estimators": 500, "w": 0.25, "cols": ["a", "b"], "n_test": 10, "n_test_weekend": 0, "no_train": False,
                     "key": f"{t}{h}{y}", "opora": "o", "source": "SRC"}
                (d / f"{t}_h{h}_{y}.json").write_text(json.dumps(m), encoding="utf-8")
    return S.Src(doc=H.SRC.doc, cells=tmp, setka=H.SRC.setka)


def test_is_inside_known_answers_on_edges():
    ok = {**P0, "n_estimators": 500}
    assert S.is_inside(ok)
    for k, lo, hi in [(k, RANGES[k][0], RANGES[k][1]) for k in RANGES]:
        assert S.is_inside({**ok, k: lo}) and S.is_inside({**ok, k: hi})
        eps = 1e-6
        assert not S.is_inside({**ok, k: lo - eps}) and not S.is_inside({**ok, k: hi + eps}), k


def test_synthetic_all_inside_27_rows(tmp_path):
    src = synth(tmp_path)
    hy = S.hyper(src, VER)
    assert len(hy) == 27 and all(r["inside"] for r in hy) and {r["edge"] for r in hy} == {8}
    assert "27 из 27" in T.md(src, VER, hy)


def test_synthetic_value_outside_range_is_no_and_counted(tmp_path):
    src = synth(tmp_path, over={(5, 2020): {"max_depth": 9}})
    hy = S.hyper(src, VER)
    bad = [(r["h"], r["year"]) for r in hy if not r["inside"]]
    assert bad == [(5, 2020)]
    md = T.md(src, VER, hy)
    assert "26 из 27" in md
    row5 = next(ln for ln in md.splitlines() if ln.startswith("h5 "))
    assert row5.split().count("нет") == 1 and row5.split()[1:].index("нет") == list(ANCHORS).index(2020)


def test_synthetic_below_lower_bound_learning_rate_is_no(tmp_path):
    src = synth(tmp_path, over={(1, 2017): {"learning_rate": 0.005}})
    assert [(r["h"], r["year"]) for r in S.hyper(src, VER) if not r["inside"]] == [(1, 2017)]


def test_different_values_between_tickers_are_an_error(tmp_path):
    src = synth(tmp_path, odd_ticker=("AFLT", 22, 2025))
    with pytest.raises(ValueError, match="отличаются"):
        S.hyper(src, VER)


def test_missing_cell_is_an_error(tmp_path):
    src = synth(tmp_path)
    (tmp_path / "SYN" / "SBER_h5_2021.json").unlink()
    with pytest.raises(FileNotFoundError):
        S.hyper(src, VER)


def test_anchors_with_equal_values_are_merged_and_different_year_is_separate(tmp_path):
    src = synth(tmp_path, over={(22, 2020): {"reg_lambda": 4.0}})
    hy = S.hyper(src, VER)
    gr = T.groups([r for r in hy if r["h"] == 22])
    assert [[x["year"] for x in g] for g in gr] == [[2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025], [2020]]
    md = T.md(src, VER, hy)
    assert "Якоря 2017–2019, 2021–2025 (8 из 9)" in md and "Якорь 2020 (1 из 9)" in md


def test_grid_index_known_answers():
    rows = S.grid_rows(H.SRC)
    r0, r32 = rows[0], rows[32]
    assert S.grid_index(H.SRC, {k: r0[k] for k in S.GRID_PARAMS}) == 0
    assert S.grid_index(H.SRC, {k: r32[k] for k in S.GRID_PARAMS}) == 32
    assert S.grid_index(H.SRC, {**{k: r32[k] for k in S.GRID_PARAMS}, "max_depth": 4}) is None


def real_hy():
    return S.hyper(H.SRC, S.version(H.SRC))


def test_real_csv_has_27_rows_equal_to_cell_meta():
    ver = S.version(H.SRC)
    rows = list(csv.DictReader(io.StringIO("\n".join(ln for ln in H.built()["GIPERPARAMETRY.csv"].splitlines() if not ln.startswith("#"))), delimiter=";"))
    assert len(rows) == 27 and {(int(r["h"]), int(r["yakor"])) for r in rows} == {(h, y) for h in HORIZONS for y in ANCHORS}
    for r in rows:
        h, y = int(r["h"]), int(r["yakor"])
        m = json.loads((H.SRC.cells / ver[h]["stupen"] / f"AFLT_h{h}_{y}.json").read_text(encoding="utf-8"))
        assert r["stupen"] == ver[h]["stupen"] and r["forma"] == ver[h]["forma"]
        for k in S.GRID_PARAMS:
            assert float(r[k]) == float(m["params"][k]), (h, y, k)
        assert int(r["n_estimators"]) == m["n_estimators"] and float(r["dolya_popravki"]) == m["w"]
        assert r["vnutri_diapazona"] == "da" and r["tochka_setki"] == "32"


def test_real_inside_count_matches_independent_check():
    hy = real_hy()
    n = sum(all(RANGES[k][0] <= r["params"][k] <= RANGES[k][1] for k in RANGES) for r in hy)
    assert n == sum(r["inside"] for r in hy) == 27
    assert f"внутри диапазонов {n} из {len(hy)} пар" in H.text()


def test_real_md_width_and_header():
    md = H.built()["GIPERPARAMETRY.md"]
    assert T.too_wide(md) == [] and md.startswith("# Гиперпараметры итоговой модели")
    assert "Пары (h, якорь) внутри диапазонов таблицы 2.6: 27 из 27" in md
