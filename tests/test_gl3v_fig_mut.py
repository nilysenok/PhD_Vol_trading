"""Рисунки главы 3 (Р2-FIG): мутанты ловятся; gjrz из сводки подхватывается, а `--check` краснеет до `--write`."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

import gl3v_fig_helpers as H
from models_v2.gl3v.fig import build, data, spec, tables
from models_v2.gl3v.fig.tables import NoSeries


@pytest.fixture(scope="module")
def honest(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("figmut")
    m, t = H.make(tmp)
    out = tmp / "FIG"
    build.write(out, m, t)
    return tmp, out, m, t


def copy_tree(honest, name):
    tmp, out, m, t = honest
    dst = tmp.parent / name
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(tmp, dst)
    return dst / "FIG", dst / "m17", dst / "tab"


def test_honest_is_green(honest):
    _, out, m, t = honest
    assert build.check(out, m, t) == 0


def test_year_row_dropped_from_table_is_caught(honest, tmp_path):
    out, m, t = copy_tree(honest, "m_year")
    y = pd.read_csv(m / "M17_YEAR.csv")
    y = y[~((y.model == "t2") & (y.h == 5) & (y.year == 2025))]  # ряд года выброшен
    y.to_csv(m / "M17_YEAR.csv", index=False)
    assert build.check(out, m, t) == 1


def test_value_changed_in_csv_is_caught(honest):
    out, m, t = copy_tree(honest, "m_csv")
    p = out / "fig_3_3.csv"
    txt = p.read_text(encoding="utf-8")
    p.write_text(txt.replace(f"{H.val('t1_final', 22, 2019):.6f}", "0.123456", 1), encoding="utf-8")
    assert build.check(out, m, t) == 1


def test_value_changed_in_table_is_caught(honest):
    out, m, t = copy_tree(honest, "m_tab")
    a = pd.read_csv(m / "M17_ALL.csv")
    a.loc[(a.model == "t3") & (a.h == 1) & (a.window == "y2019"), "M17"] = 9.0
    a.to_csv(m / "M17_ALL.csv", index=False)
    assert build.check(out, m, t) == 1


def test_png_of_other_csv_or_missing_png_is_caught(honest):
    out, m, t = copy_tree(honest, "m_png")
    shutil.copy(out / "fig_3_2.png", out / "fig_3_1.png")  # PNG нарисован не по CSV рисунка
    assert build.check(out, m, t) == 1
    shutil.copy(out / "fig_3_3.png", out / "fig_3_2.png")
    (out / "fig_3_3.png").unlink()
    assert build.check(out, m, t) == 1


def test_reestr_edited_is_caught(honest):
    out, m, t = copy_tree(honest, "m_reestr")
    p = out / "FIG_REESTR.md"
    p.write_text(p.read_text(encoding="utf-8").replace("Генерируется", "Руками", 1), encoding="utf-8")
    assert build.check(out, m, t) == 1


def expected_ok(t) -> None:
    """Независимая сверка данных рисунка 3.4 и 3.6 с таблицей: значения, D1 отдельно, порядок, выбор ряда GJR."""
    d = data.build(next(f for f in spec.FIGS if f.num == "3.4"), t)
    for r in d.rows:
        key = r["series_key"]
        assert r["M17"] == H.val(key, r["x"], 2019) and r["D1"] == H.d1(key, r["x"], 2019)
    assert d.keys["GJR-GARCH"] == "gjrz"
    d6 = data.build(next(f for f in spec.FIGS if f.num == "3.6"), t)
    order = list(dict.fromkeys(r["series"] for r in d6.rows))
    avg = {s: sum(r["M17"] for r in d6.rows if r["series"] == s) for s in order}
    assert order == sorted(order, key=lambda s: (avg[s], s))


def test_known_answer_honest(tmp_path):
    expected_ok(H.load(tmp_path, with_gjrz=True))


def test_mutation_d1_in_m17_column_is_caught(tmp_path, monkeypatch):
    t = H.load(tmp_path, with_gjrz=True)
    orig = data._row
    monkeypatch.setattr(data, "_row", lambda fig, s, x, w, k, n, m, d, pk, pm, pd_: orig(fig, s, x, w, k, n, d, m, pk, pd_, pm))
    with pytest.raises(AssertionError):
        expected_ok(t)


def test_mutation_no_sort_is_caught(tmp_path, monkeypatch):
    t = H.load(tmp_path, with_gjrz=True)
    monkeypatch.setattr(data, "_sorted", lambda rows: rows)
    with pytest.raises(AssertionError):
        expected_ok(t)


def test_mutation_gjrz_ignored_is_caught(tmp_path, monkeypatch):
    t = H.load(tmp_path, with_gjrz=True)
    monkeypatch.setattr(spec, "NOW", {**spec.NOW, "GJR-GARCH": ("gjr",)})
    with pytest.raises(AssertionError):
        expected_ok(t)


def test_mutation_ticker_count_unchecked_is_caught(tmp_path, monkeypatch):
    t = H.load(tmp_path, tick=16)
    with pytest.raises(NoSeries):
        data.build(spec.FIGS[0], t)
    monkeypatch.setattr(tables, "_check_row", lambda *a: None)  # мутант: 16 бумаг принимается молча
    data.build(spec.FIGS[0], t)  # не падает — значит, без проверки отказа нет; honest-вариант выше падает


def test_gjrz_appears_in_tables_check_red_until_write(tmp_path):
    m, t = H.make(tmp_path)
    out = tmp_path / "FIG"
    build.write(out, m, t)
    assert build.check(out, m, t) == 0
    assert "gjrz" not in (out / "fig_3_1.csv").read_text(encoding="utf-8")
    H.make(tmp_path, with_gjrz=True)  # волна 2b: в сводке появился gjrz
    assert build.check(out, m, t) == 1
    build.write(out, m, t)
    assert build.check(out, m, t) == 0
    assert "gjrz" in (out / "fig_3_1.csv").read_text(encoding="utf-8")
