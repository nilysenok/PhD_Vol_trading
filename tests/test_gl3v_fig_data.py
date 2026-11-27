"""Рисунки главы 3 (Р2-FIG): данные рисунков равны таблицам М17 — известный ответ на синтетических сводках."""
from __future__ import annotations

import pytest

import gl3v_fig_helpers as H
from models_v2.gl3v.fig import data, render, spec, tables
from models_v2.gl3v.fig.tables import NoSeries


def fig(num):
    return next(f for f in spec.FIGS if f.num == num)


def rows_of(d, series):
    return [r for r in d.rows if r["series"] == series]


def test_bar_values_are_table_values_and_d1_separate(tmp_path):
    t = H.load(tmp_path, with_gjrz=True)
    d = data.build(fig("3.2"), t)
    assert [(r["series"], r["x"]) for r in d.rows] == [("HAR-J", 5), ("GJR-GARCH", 5)]
    har, gjr = d.rows
    assert (har["series_key"], har["M17"], har["D1"]) == ("t1_final", H.val("t1_final", 5, 2019), H.d1("t1_final", 5, 2019))
    assert gjr["series_key"] == "gjrz" and gjr["M17"] == H.val("gjrz", 5, 2019)
    assert har["M17"] != har["D1"] and har["M17_print"] == H.val("har_t19", 5, 2019) and har["print_key"] == "har_t19"


def test_gjr_falls_back_to_gjr_with_note_and_takes_gjrz_when_present(tmp_path):
    d = data.build(fig("3.1"), H.load(tmp_path / "a"))
    assert d.keys["GJR-GARCH"] == "gjr" and any("gjrz" in n for n in d.notes)
    d2 = data.build(fig("3.1"), H.load(tmp_path / "b", with_gjrz=True))
    assert d2.keys["GJR-GARCH"] == "gjrz" and not any("gjrz" in n for n in d2.notes)


def test_categories_are_means_and_sorted_by_mean(tmp_path):
    t = H.load(tmp_path)
    d = data.build(fig("3.5"), t)
    boost = rows_of(d, "Бустинг")
    for r in boost:
        assert r["M17"] == pytest.approx((H.val("t2", r["x"], 2019) + H.val("t3", r["x"], 2019)) / 2, abs=1e-12)
        assert r["D1"] == pytest.approx((H.d1("t2", r["x"], 2019) + H.d1("t3", r["x"], 2019)) / 2, abs=1e-12)
    order = list(dict.fromkeys(r["series"] for r in d.rows))
    avg = {s: sum(r["M17"] for r in rows_of(d, s)) / 3 for s in order}
    assert order == sorted(order, key=lambda s: (avg[s], s))
    assert len(d.rows) == 12


def test_seven_models_all_horizons(tmp_path):
    d = data.build(fig("3.6"), H.load(tmp_path))
    assert len(d.rows) == 21 and {r["series"] for r in d.rows} == set(spec.SERIES_ORDER)


def test_lines_years_and_short_hybrid(tmp_path):
    d = data.build(fig("3.8"), H.load(tmp_path))
    har = rows_of(d, "HAR-J")
    assert [r["x"] for r in har] == list(spec.YEARS) and har[5]["M17"] == H.val("t1_final", 5, 2022)
    assert har[5]["D1"] == H.d1("t1_final", 5, 2022)
    hyb = rows_of(d, "Гибрид")
    assert [r["x"] for r in hyb] == [2017, 2018, 2019, 2020, 2021]
    assert any("годы 2017–2021" in n for n in d.notes)
    assert all(r["x"] <= 2025 for r in d.rows)  # 2026 в рисунки не входит


def test_year_row_missing_in_the_middle_refused(tmp_path):
    t = H.load(tmp_path, drop=("t2", 5, 2020))
    with pytest.raises(NoSeries, match="дыра"):
        data.build(fig("3.8"), t)


def test_sixteen_tickers_refused(tmp_path):
    with pytest.raises(NoSeries, match="16"):
        data.build(fig("3.1"), H.load(tmp_path, tick=16))
    with pytest.raises(NoSeries, match="16"):
        data.build(fig("3.9"), H.load(tmp_path / "y", tick=16))


def test_missing_series_refused(tmp_path):
    t = H.load(tmp_path)
    all_ = t.all[t.all["model"] != "t3"]
    with pytest.raises(NoSeries, match="LightGBM"):
        data.build(fig("3.6"), tables.Tables(all_, t.year, t.figser, t.shas))


def test_csv_text_format_is_stable(tmp_path):
    d = data.build(fig("3.1"), H.load(tmp_path))
    txt = render.csv_text(d)
    assert txt.splitlines()[0] == ",".join(data.COLS) and txt.endswith("\n") and "\r" not in txt
    assert f"{H.val('t1_final', 1, 2019):.6f}" in txt.splitlines()[1]


def test_reestr_mentions_dissertation_mismatch_from_table(tmp_path):
    t = H.load(tmp_path)
    d = data.build_all(t)
    text = render.files(d, t)["FIG_REESTR.md"]
    line = next(x for x in text.splitlines() if x.startswith("| 3.8 "))
    assert "Гибрид (макс. расхождение 0.421200, 2022)" in line
    assert "равны сохранённым" in next(x for x in text.splitlines() if x.startswith("| 3.7 "))
