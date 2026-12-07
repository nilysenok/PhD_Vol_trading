"""st31: известные ответы опор круга 10. (а) синтетика с известными коэффициентами (варианты 0 и s, графики k и g, окна 62 и e); (б) границы прогноза (1,25 в шкале RV, замена средним), пол, границы v0,
порог 100 пар, пустая лента; (в) календарь окна и границы графика (число пар обучения); (г) справка st равна ячейкам `T18gp_0`; загрузчик с sha256; таблица dev (ширина, годы, выбор из шести с окном 62).
Мутанты: скачок под логарифмом; верхняя граница без множителя 1,25; окно 62 от даты прогноза — тесты обязаны их ловить."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_ryad as R25, st25_synt as S, st31_dev as D, st31_engine as E, st31_reg as G, st31_ryad as R, st31_st as ST

PS = S.synthetic_panel(tickers=("AAA", "BBB"), seed=3)
CASES = [(o, w, g) for o in ("0", "s") for w in ("62", "e") for g in ("k", "g")]


def known_panel(own: str, seed: int = 3):
    """Панель, где ln(y_h + EPS) = X·b точно (шума нет); X — регрессоры опоры без пола."""
    p = S.synthetic_panel(tickers=("AAA", "BBB"), seed=seed)
    pr = G.prep(p)
    X, ok = G.design_rows(pr, own, None, np.arange(len(p)))
    rng = np.random.default_rng(seed)
    b = rng.uniform(0.05, 0.3, X.shape[1])
    b[0] = 0.6
    with np.errstate(all="ignore"):  # строки без полных окон — заглушка, их отбрасывает движок
        z = np.where(ok, X @ b, -9.0)
    for h in S.HORIZONS:
        p[f"y{h}"] = np.exp(z) - G.EPS
    return p, pr, b, X, ok


@pytest.mark.parametrize("own,win,graph", CASES)
def test_known_coefficients_and_forecast_recovered_synthetic(own, win, graph):
    p, pr, b, X, ok = known_panel(own)
    name = f"l{own}{win}{graph}"
    fr, info = E.forecast(p, name, 5, pr)
    assert len(info) >= 12  # 2 бумаги × не менее 6 якорей
    for v in info.values():
        np.testing.assert_allclose(v["coef"], b, rtol=1e-6, atol=1e-8)  # коэффициенты якоря равны истинным
    sel = np.isfinite(fr["f"].to_numpy()) & ~fr["repl"].to_numpy() & ok
    if own == "s":  # v0 при прогнозе ограничен: сравниваем строки, где v0 внутри границ обучающих пар
        inside = np.array([(lambda v: v is not None and v["v0b"][0] <= pr.v0[i] <= v["v0b"][1])(info.get((int(y), t))) for i, (y, t) in enumerate(zip(fr["yakor"], fr["ticker"]))])
        sel &= inside
    assert sel.sum() > 0.4 * ok.sum()
    with np.errstate(all="ignore"):
        z_true = X @ b
    np.testing.assert_allclose(np.log(fr["f"].to_numpy()[sel]), z_true[sel], rtol=1e-6)
    assert (fr["opora"].dropna() == np.log(fr["f"].dropna())).all() and (fr["pravilo"] == name).sum() == np.isfinite(fr["f"]).sum()


def test_mutant_jump_under_log_instead_of_power_is_caught(monkeypatch):
    p, pr, b, X, ok = known_panel("0")  # данные сгенерированы степенной формой скачка
    monkeypatch.setattr(G, "jump_feat", lambda j: np.log(np.asarray(j, float) + G.EPS))
    bad = G.prep(p)
    _, info = E.forecast(p, "l062g", 5, bad)
    assert not all(np.allclose(v["coef"], b, rtol=1e-3, atol=1e-6) for v in info.values())


def _fit_stub(c: float, v0b=None):
    """Регрессия, дающая z = c на любой пригодной строке: все коэффициенты нули, кроме константы; цель обучения — min 1, max 2, среднее ln = 0,3."""
    b = np.zeros(10 + (2 if v0b else 0))
    b[0] = c
    return SimpleNamespace(b=b, floor=None, stats=(1.0, 2.0, 0.3), v0b=v0b, n=100, tr=None)


def _pr_stub(n=3):
    return SimpleNamespace(R=np.ones((n, 3)), J=np.zeros((n, 6)), okw=np.ones(n, bool), sn=np.full(n, 0.5), v0=np.zeros(n), d0=np.ones(n))


def check_bounds(predict) -> None:
    """Известный ответ: верхняя граница RV = max · 1,25^(1/λ) = 2 · 1,4289; нижняя — min RV; не конечный и непригодная строка — среднее ln цели."""
    up = np.log(2.0) + np.log(1.25) / G.LAM
    pr = _pr_stub(1)
    for c, repl in ((up - 0.01, False), (up + 0.01, True), (np.log(2.0 * 1.3), False), (np.log(2.0 * 1.5), True), (np.log(1.0) + 0.001, False), (np.log(1.0) - 0.001, True), (np.nan, True)):
        z, bad = predict(pr, "0", _fit_stub(c), np.array([0]))
        assert bool(bad[0]) is repl, (c, repl)
        assert z[0] == (0.3 if repl else c)
    pr.okw[0] = False
    z, bad = predict(pr, "0", _fit_stub(np.log(1.5)), np.array([0]))
    assert bad[0] and z[0] == 0.3  # окно не полно — то же среднее


def test_forecast_bounds_known_answer_and_mutant_without_1_25(monkeypatch):
    check_bounds(G.predict)
    monkeypatch.setattr(G, "K_UP", 1.0)
    with pytest.raises(AssertionError):
        check_bounds(G.predict)


def test_v0_clipped_to_training_range_at_forecast():
    pr = _pr_stub(2)
    pr.v0 = np.array([-5.0, 5.0])
    f = _fit_stub(0.5, v0b=(-1.0, 2.0))
    f.b[-1] = 0.1  # коэффициент v0
    f.stats = (0.0, 10.0, 0.3)
    z, bad = G.predict(pr, "s", f, np.array([0, 1]))
    np.testing.assert_allclose(z, [0.5 - 0.1, 0.5 + 0.2])  # v0 ограничен [−1; 2], а не взят как есть
    assert not bad.any()


def test_floor_known_answer_applies_to_regressors_and_target():
    p = S.synthetic_panel(tickers=("AAA",), seed=5)
    pr = G.prep(p)
    ix = np.arange(len(p))
    cand = np.flatnonzero(((p["date"] >= "2015-01-01") & (p["date"] < "2016-06-01")).to_numpy())
    raw = p["y5"].to_numpy(float)
    yln = np.log(raw + G.EPS)
    f = G.fit(pr, "p", raw, yln, cand, ix)
    fl = float(np.percentile(pr.d0[cand], 1.0))
    assert f.floor == fl and f.n == len(cand)
    R = np.maximum(pr.R[cand], fl)
    X = np.column_stack([np.ones(len(cand)), np.log(R), pr.J[cand], pr.sn[cand], pr.v0[cand]])
    want, *_ = np.linalg.lstsq(X, np.maximum(yln[cand], np.log(fl + G.EPS)), rcond=None)
    np.testing.assert_allclose(f.b, want, rtol=1e-9)
    assert not np.allclose(f.b, np.linalg.lstsq(X, yln[cand], rcond=None)[0])  # без пола цели коэффициенты другие — пол не пустой
    assert G.fit(pr, "s", raw, yln, cand, ix).floor is None


def test_threshold_100_pairs_and_empty_tape():
    pr = G.prep(PS)
    ix = np.flatnonzero((PS["ticker"] == "AAA").to_numpy())
    raw = PS["y5"].to_numpy(float)
    yln = np.log(raw + G.EPS)
    cand = ix[30:]
    assert G.fit(pr, "0", raw, yln, cand[:99], ix) is None and G.fit(pr, "0", raw, yln, cand[:100], ix).n == 100
    early = E.forecast(PS[PS["date"] < pd.Timestamp("2014-08-01")].reset_index(drop=True), "lp62g", 5)[0]
    assert (early["pravilo"] == "net").all() and early["f"].isna().all()
    fe, ie = E.forecast(PS.iloc[:0], "l062k", 1)
    assert len(fe) == 0 and not ie


@pytest.mark.parametrize("name,y,lo,hi", [("l062g", 2020, "2014-11-01", "2020-01-01"), ("l062k", 2020, "2013-11-01", "2019-01-01"), ("l0eg", 2020, None, "2020-01-01"),
                                          ("l0ek", 2020, None, "2019-01-01"), ("lp62g", 2019, "2013-11-01", "2019-01-01")])
def test_window_and_boundary_calendar_known_pair_counts(name, y, lo, hi):
    """Число пар обучения якоря 01.01.y: дата пары в [lo; hi), цель закрыта до 01.01.y; календарь задан литералами (не арифметикой модуля)."""
    p = PS
    _, info = E.forecast(p, name, 5)
    tk = p["ticker"] == "AAA"
    d, tp = p["date"], p["tp5"]
    n = tk & (d >= pd.Timestamp(lo or "2000-01-01")) & (d < pd.Timestamp(hi)) & (tp < pd.Timestamp(f"{y}-01-01")) & p["y5"].notna()
    first = p.loc[tk, "date"].iloc[21]  # окна 22 строк бумаги не полны раньше
    n &= d >= first
    assert info[(y, "AAA")]["n"] == int(n.sum())


def test_mutant_window_from_forecast_date_instead_of_boundary_is_caught(monkeypatch):
    monkeypatch.setattr(G, "window_lo", lambda b, win: None if win == "e" else b + pd.DateOffset(months=6 - G.WIN_MONTHS))  # «от середины года прогноза»
    _, info = E.forecast(PS, "l062g", 5)
    tk = PS["ticker"] == "AAA"
    n = tk & (PS["date"] >= "2014-11-01") & (PS["date"] < "2020-01-01") & (PS["tp5"] < "2020-01-01") & PS["y5"].notna()
    assert info[(2020, "AAA")]["n"] != int(n.sum())


def test_st_known_answer_synthetic_and_real_cells():
    fr, _ = ST.forecast(PS, 5)
    assert set(fr["pravilo"]) == {"st", "net"} and (fr["opora"].dropna() == np.log(fr["f"].dropna())).all()
    early = fr[fr["date"].dt.year == 2014]
    assert (early["pravilo"] == "net").all()  # истории нет — опоры нет
    p = R25.load_panel()
    assert ST.sverka(p, {h: ST.forecast(p, h)[0] for h in (1, 22)})  # ячейки T18gp_0, якоря 2017–2021, допуск 1e-10


def test_st_sverka_detects_a_shifted_row():
    p = R25.load_panel()
    fr, _ = ST.forecast(p, 1)
    bad = fr.copy()
    bad.loc[bad["date"].dt.year == 2019, "opora"] += 1e-6
    assert not ST.sverka(p, {1: bad})


def test_api_write_load_and_sha_guard(tmp_path):
    p = S.synthetic_panel(tickers=("AAA",), end="2016-12-30")
    vs = ("lp62k", "st")
    out = R.write_all(p, tmp_path, vs)
    assert len(out) == 6
    for v in vs:
        for h in (1, 5, 22):
            got = R.load_opora(v, h, tmp_path)
            assert list(got.columns) == ["ticker", "date", "h", "f", "opora", "repl", "yakor", "pravilo", "n_par"]
            pd.testing.assert_frame_equal(got, R.build(p, v, h)[0], check_exact=True)
    assert R.check_all(p, tmp_path, vs)
    with pytest.raises(ValueError):
        R.load_opora("p1", 1, tmp_path)  # чужой вариант
    f = R.path("lp62k", 1, tmp_path)
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError):
        R.load_opora("lp62k", 1, tmp_path)
    with pytest.raises(FileNotFoundError):
        R.load_opora("st", 1, tmp_path / "net")
    assert len(R.VARIANTS) == 13 and len(set(R.VARIANTS)) == 13


def test_s2_frame_uses_only_past_rows_known_answer():
    p = S.synthetic_panel(tickers=("AAA",), seed=9)
    e = np.where(np.arange(len(p)) % 2 == 0, 1.0, -1.0)
    opora = np.log(p["y5"].to_numpy(float) + G.EPS) - e
    s = D.s2_frame(p, opora, 5).set_index("year")
    ok = p["y5"].notna() & (p["y5"] > 0)
    for Y in (2017, 2020):
        past = ok & (p["tp5"] < pd.Timestamp(f"{Y}-01-01"))
        val = past & (p["date"].dt.year == Y - 1)
        assert abs(s.loc[Y, "s2_tr"] - np.var(e[past.to_numpy()], ddof=1)) < 1e-12 and abs(s.loc[Y, "s2_val"] - np.var(e[val.to_numpy()], ddof=1)) < 1e-12
    e2 = e.copy()
    e2[(p["tp5"] >= pd.Timestamp("2020-01-01")).fillna(True).to_numpy()] = 30.0  # цели 2020+ не влияют на s2 якоря 2020
    assert D.s2_frame(p, np.log(p["y5"].to_numpy(float) + G.EPS) - e2, 5).set_index("year").loc[2020, "s2_tr"] == s.loc[2020, "s2_tr"]


def test_best_form_choice_only_among_window_62_and_ties():
    assert D.best({"exp": 0.3, "T2a": 0.29, "T2b": 0.29}) == ("T2a", 0.29)
    ratios = {n: 1.0 for n in E.NAMES}
    assert D.choose(ratios) == "l062k"  # равенство — первая по порядку
    ratios.update({"l0eg": 0.5, "lp62g": 0.9, "l062k": 0.95})
    assert D.choose(ratios) == "lp62g"  # опора с окном «вся история» в выбор не входит, даже лучшая


def test_dev_table_width_and_no_late_years(tmp_path):
    forms = lambda a, b, c: {"exp": a, "T2a": b, "T2b": c}  # noqa: E731
    m = {n: {h: forms(0.31 + i / 1000, 0.29 + i / 1000, 0.30) for h in (1, 5, 22)} for i, n in enumerate(D.REFS)}
    m["p1"] = {h: {"exp": 0.3} for h in (1, 5, 22)}
    rows = D.table_rows(m)
    D.write_table(rows, tmp_path)
    md = (tmp_path / "OPORY_K10_dev.md").read_text().split("\n")
    assert max(len(x) for x in md) <= 60
    assert rows[-1] == ["для деревьев выбрана", "l062k", "", "", ""] and len(rows) == 3 + 13 * 5  # шапка, K14, 13 опор по 5 строк, выбор
    txt = "\n".join(md) + (tmp_path / "OPORY_K10_dev.csv").read_text()
    for yr in range(2022, 2027):
        assert str(yr) not in txt
