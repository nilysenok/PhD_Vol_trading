"""st29 (К9-Л2), связь c: base_margin = ln опоры + c(бумага, год y строки); c — среднее (ln(RV цели + EPS) − ln опоры) по строкам бумаги с опорой и целью, закрытой до 01.01.y; < 100 строк — c = 0.
Известные ответы: постоянное расхождение 0,3 → c = 0,3; порог 99 / 100; граница 31.12 / 01.01; порча данных с целью не раньше 01.01.y не меняет c года y (и меняет c года y+1 — тест чувствителен).
Мутанты (каждый пойман): сдвиг с участием строк года y; сдвиг разный в разных ячейках (считается по строкам ячейки)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from test_gl3v_xgbtik_st29_helpers import COLS, GRID, NS, Spy, patch_setup, ryad_f, world  # noqa: F401  (фикстура world)

from models_v2.gl3v.xgbtik import consts, st29_cell as C, st29_opora as OP

H5, EPS = 5, consts.EPS


def series(n: int, tp: str, shift: float = 0.3, years=(2015, 2016)) -> tuple:
    """n строк с целью, закрытой в день tp, расхождение ln(RV + EPS) − опора = shift, + по строке в каждом году из years (чтобы год присутствовал)."""
    op = np.linspace(-9.0, -8.0, n)
    date = pd.Series(pd.to_datetime(["2015-03-02"] * n))
    tpd = pd.Series(pd.to_datetime([tp] * n))
    rv = pd.Series(np.exp(op + shift) - EPS)
    ex = pd.DataFrame({"date": pd.to_datetime([f"{y}-06-01" for y in years]), "tp": pd.NaT, "rv": np.nan, "op": np.nan})
    d = pd.concat([pd.DataFrame({"date": date, "tp": tpd, "rv": rv, "op": op}), ex], ignore_index=True)
    return d["date"], d["tp"], d["rv"], d["op"]


def test_shift_known_answer_constant_gap():
    d, tp, rv, op = series(300, "2015-06-01")
    sh = OP.year_shifts(d, tp, rv, op)
    assert sh[2015] == 0.0 and abs(sh[2016] - 0.3) < 1e-9  # в 2015-м целей, закрытых до 01.01.2015, нет → 0


def test_shift_threshold_99_vs_100():
    assert OP.MIN_PAR == 100
    assert OP.year_shifts(*series(99, "2015-06-01"))[2016] == 0.0
    assert abs(OP.year_shifts(*series(100, "2015-06-01"))[2016] - 0.3) < 1e-9


def test_shift_boundary_jan1_excluded_dec31_included():
    d, tp, rv, op = series(100, "2015-12-31", years=(2015, 2016, 2017))
    d2, tp2, rv2, op2 = series(1, "2016-01-01", shift=50.0)
    sh = OP.year_shifts(pd.concat([d, d2], ignore_index=True), pd.concat([tp, tp2], ignore_index=True), pd.concat([rv, rv2], ignore_index=True), pd.concat([op, op2], ignore_index=True))
    assert abs(sh[2016] - 0.3) < 1e-9  # цель 01.01.2016 в c года 2016 не входит; цель 31.12.2015 входит
    assert 0.3 < sh[2017] < 1.0  # а в c года 2017 входит


def test_shift_equal_for_all_rows_of_ticker_year(world):
    f = world.full[("c", H5)]
    g = f[(f["ticker"] == "BBB") & f["opora"].notna()]
    assert (g.groupby(g["date"].dt.year)["cshift"].nunique() == 1).all()
    assert np.allclose(f["bm"], f["opora"] + f["cshift"], rtol=0, atol=1e-15, equal_nan=True)


def independent_shift(world, t: str, y: int) -> float:
    """c без `st29_opora`: прямой отбор по панели и ряду опоры из файла."""
    f = ryad_f(world, H5)
    p = world.panel[world.panel["ticker"] == t].set_index("date")
    op = np.log(f.loc[t].reindex(p.index))
    ok = op.notna() & p[f"y{H5}"].notna() & (p[f"tp{H5}"] < pd.Timestamp(year=y, month=1, day=1))
    return float((np.log(p.loc[ok, f"y{H5}"] + EPS) - op[ok]).mean()) if ok.sum() >= 100 else 0.0


def test_shift_equals_independent_recount(world):
    f = world.full[("c", H5)]
    for t in ("AAA", "CCC"):
        for y in (2016, 2017, 2018, 2019, 2020):
            got = f.loc[(f["ticker"] == t) & (f["date"].dt.year == y) & f["opora"].notna(), "cshift"]
            assert np.allclose(got, independent_shift(world, t, y), rtol=0, atol=1e-12), (t, y)


def corrupted_shifts(world, y: int) -> tuple:
    """(c до порчи, c после порчи y5 всех строк с целью не раньше 01.01.y) по строкам панели."""
    f0 = world.full[("c", H5)]
    f1 = f0.copy()
    bad = f1[f"tp{H5}"] >= pd.Timestamp(year=y, month=1, day=1)
    f1.loc[bad, f"y{H5}"] = f1.loc[bad, f"y{H5}"] * 7.0
    return f0["cshift"].to_numpy(), OP.shift_column(f1, H5)


def test_shift_of_year_y_ignores_targets_closed_since_jan1_y(world):
    c0, c1 = corrupted_shifts(world, 2018)
    f = world.full[("c", H5)]
    early, y19 = (f["date"].dt.year <= 2018).to_numpy(), (f["date"].dt.year == 2019).to_numpy()
    assert np.array_equal(c0[early], c1[early])  # года ≤ 2018 не видят целей, закрытых с 01.01.2018
    assert not np.allclose(c0[y19], c1[y19])  # а 2019 видит: тест чувствителен


def test_mutant_shift_with_rows_of_year_y_is_caught(world, monkeypatch):
    def with_year_y(date, tp, rv, opora):
        d = np.log(rv.to_numpy(dtype=float) + EPS) - opora.to_numpy(dtype=float)
        ok = (opora.notna() & rv.notna() & tp.notna()).to_numpy()
        out = {}
        for y in sorted(set(date.dt.year)):
            m = ok & (tp.to_numpy() < np.datetime64(pd.Timestamp(year=y + 1, month=1, day=1)))  # год y заглядывает в себя
            out[y] = float(np.mean(d[m])) if int(m.sum()) >= OP.MIN_PAR else 0.0
        return out

    monkeypatch.setattr(OP, "year_shifts", with_year_y)
    c0, c1 = corrupted_shifts(world, 2018)
    f = world.full[("c", H5)]
    early = (f["date"].dt.year <= 2018).to_numpy()
    assert not np.array_equal(c0[early], c1[early])  # мутант заглядывает — порча года 2018 меняет c 2018: боевой тест выше его бы упал


def run_two_anchors(full, monkeypatch):
    out = []
    for year in (2018, 2019):
        spy = Spy(monkeypatch, H5)
        C.final_cell(full, "T26kc12_5", "BBB", H5, year, COLS, GRID, 1, NS[1], 1, True)
        out.append(pd.concat([pd.Series(r.bm, index=pd.MultiIndex.from_frame(r.keys)) for r in spy.rec]))
    return out


def same_on_overlap(a: pd.Series, b: pd.Series) -> bool:
    a, b = a[~a.index.duplicated()], b[~b.index.duplicated()]
    common = a.index.intersection(b.index)
    return len(common) > 100 and bool(np.array_equal(a.loc[common].to_numpy(), b.loc[common].to_numpy()))


def test_same_bm_in_every_cell_and_equals_full(world, monkeypatch):
    full = world.full[("c", H5)]
    a, b = run_two_anchors(full, monkeypatch)
    assert same_on_overlap(a, b)
    ref = full.set_index(["ticker", "date"])["bm"]
    for s in (a, b):
        assert np.allclose(s.to_numpy(), ref.reindex(s.index).to_numpy(), rtol=0, atol=1e-12)


def test_mutant_shift_differs_between_cells_is_caught(world, monkeypatch):
    def per_cell(c):
        op = c.df["opora"].to_numpy(dtype=float)
        gap = np.log(c.rv + EPS) - op
        c.bm = op + float(np.nanmean(gap[c.fin]))  # c по строкам итоговой модели ЯЧЕЙКИ: у каждого якоря своё
        return c

    patch_setup(monkeypatch, per_cell)
    a, b = run_two_anchors(world.full[("c", H5)], monkeypatch)
    assert not same_on_overlap(a, b)


def test_q_link_has_no_shift(world):
    q = world.full[("q", H5)]
    assert (q["cshift"] == 0.0).all() and np.array_equal(q["bm"].to_numpy(), q["opora"].to_numpy(), equal_nan=True)


def test_link_name_checked(world):
    with pytest.raises(ValueError, match="связь"):
        OP.prepare(world.panel, world.comps, "k", "x", H5, world.root)


def test_real_panel_shift_independent_recount_and_no_lookahead():
    if not consts.MATRIX.exists():
        pytest.skip("нет матрицы пакета")
    from models_v2.gl3v.xgbtik import st25_ryad as R, st27_cell as C27
    panel = pd.read_parquet(consts.MATRIX)
    full = OP.prepare(panel, C27.base_comps(panel), "k", "c", H5)
    op = R.load_opora("p1", H5).set_index(["ticker", "date"])["opora"]
    for t, y in (("SBER", 2018), ("IRAO", 2019), ("MTSS", 2021)):
        g = panel[panel["ticker"] == t]
        o = op.loc[t].reindex(g["date"]).to_numpy()
        ok = ~np.isnan(o) & g[f"y{H5}"].notna().to_numpy() & (g[f"tp{H5}"] < pd.Timestamp(year=y, month=1, day=1)).to_numpy()
        want = float((np.log(g[f"y{H5}"].to_numpy()[ok] + EPS) - o[ok]).mean()) if ok.sum() >= 100 else 0.0
        got = full.loc[(full["ticker"] == t) & (full["date"].dt.year == y) & full["opora"].notna(), "cshift"]
        assert len(got) > 100 and np.allclose(got, want, rtol=0, atol=1e-12), (t, y)
    cut = pd.Timestamp("2019-01-01")
    bad = full.copy()
    m = bad[f"tp{H5}"] >= cut
    bad.loc[m, f"y{H5}"] = bad.loc[m, f"y{H5}"] * 5.0
    early = (full["date"] < cut).to_numpy()
    assert np.array_equal(OP.shift_column(bad, H5)[early], full["cshift"].to_numpy()[early])  # строки до 2019 побитно прежние
