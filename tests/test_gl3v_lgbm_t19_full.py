"""Лист В10-T19b: тест 2019 — полный год строк (4 284). RV панели в (2019-12-30; 2020-02-10] читается только как цель строк года 2019.

Синтетика в tmp_path: сети и реальных данных нет. Тесты `test_full_year_rows_*` написаны до правки и красные на коде В9-T19 (строки теста обрезаны границей чтения).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22a import layers as Ly
from models_v2.gl3v.lgbm_h22a import load as L22
from models_v2.gl3v.lgbm_t19 import calib, cut, h22

LAST, TGT_LAST = pd.Timestamp("2019-12-30"), pd.Timestamp("2020-02-10")
BD_2019 = len(pd.bdate_range("2019-01-01", LAST))  # будни 2019 года до 2019-12-30 включительно
TICK = ("AFLT", "ALRS")
FEAT = "moex_volatility/data/features/features_all.parquet"


def _panel(tickers, until="2020-03-31", scale=1.0, tail_scale=1.0, seed=7) -> pd.DataFrame:
    """Будни 2018-03-01…until; rv за 2019-12-30 умножен на scale, за 2020-02-10 — на tail_scale (значения до границы не зависят от scale)."""
    d = pd.bdate_range("2018-03-01", until)
    rng, out = np.random.default_rng(seed), []
    for t in tickers:
        rv = np.exp(rng.normal(size=len(d)))
        rv = np.where(d > LAST, rv * scale, rv)
        rv = np.where(d > TGT_LAST, rv * tail_scale, rv)
        out.append(pd.DataFrame({"date": d, "ticker": t, "rv": rv, "a": rng.normal(size=len(d)), "b": np.arange(len(d), dtype=float)}))
    return pd.concat(out, ignore_index=True)


def _write(root, df: pd.DataFrame, rel: str = FEAT, date32: bool = False):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pandas(df.assign(date=df["date"].dt.date) if date32 else df, preserve_index=False)
    pq.write_table(t, p)
    return p


@pytest.fixture(autouse=True)
def _small_features(monkeypatch):
    monkeypatch.setattr(data, "feature_cols", lambda: ["rv", "a", "b"])


def _load(root, h: int = 1):
    log: list = []
    with cut.source(root) as sh:
        panel = data.load("dev", "diss")
    log.extend(sh.calls)
    return panel, data.pairs(panel, h, "O").reset_index(drop=True), log


# ---- строки теста: все пары с датой d в 2019 году (красные на коде В9-T19) ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("h", [1, 5, 22])
@pytest.mark.parametrize("date32", [False, True])
def test_full_year_rows_all_horizons(tmp_path, h, date32):
    _write(tmp_path, _panel(TICK), date32=date32)
    panel, pr, _ = _load(tmp_path, h)
    assert (pr["date"].dt.year == 2019).sum() == BD_2019 * len(TICK), "строки теста обязаны покрывать весь 2019 год, включая последние h сессий"
    assert pr["tp"].max() > LAST and pr["tp"].max() <= TGT_LAST and pr["date"].max() == LAST


def test_panel_has_no_row_after_last_and_no_nan_in_2019_targets(tmp_path):
    _write(tmp_path, _panel(TICK))
    panel, pr, _ = _load(tmp_path, 22)
    assert panel["date"].max() == LAST
    assert pr[pr["date"].dt.year == 2019][["y", "tp"]].notna().all().all()
    cut.check_panel(panel)
    cut.check_pairs(pr)


# ---- RV после 2019-12-30 не попадает в признаки и в обучение/остановку; только цель строк 2019 ------------------------------------------------------------------
def _frames(tmp_path, **kw):
    out = []
    for i, k in enumerate(({}, kw)):
        root = tmp_path / f"t{i}"
        _write(root, _panel(TICK, **k))
        out.append(_load(root, 22)[:2])
    return out


def _no_leak(base, pert) -> list:
    """Что отличается между панелями, различающимися только RV после 2019-12-30 (список имён; пустой — утечки нет)."""
    (pa_, pra), (pb, prb) = base, pert
    bad = [c for c in ("rv", "rv_d0", "rv_w0", "rv_m0", "a", "b") if not np.array_equal(pa_[c].to_numpy(), pb[c].to_numpy(), equal_nan=True)]
    ok = pra["tp"] <= LAST
    if not np.array_equal(pra.loc[ok, "y"].to_numpy(), prb.loc[ok, "y"].to_numpy()):
        bad.append("y закрытых пар")
    return bad


def test_ext_rv_only_changes_targets_of_open_pairs(tmp_path):
    base, pert = _frames(tmp_path, scale=1000.0)
    assert _no_leak(base, pert) == []
    (_, pra), (_, prb) = base, pert
    opn = pra["tp"] > LAST
    assert opn.sum() > 0 and not np.array_equal(pra.loc[opn, "y"], prb.loc[opn, "y"]), "цель строк 2019 года обязана читаться из RV 2020"
    fit = pra.index[pra["tp"] <= pd.Timestamp("2018-12-31")]
    assert len(fit) > 0 and np.array_equal(pra.loc[fit, "y"], prb.loc[fit, "y"]) and (pra["date"] == prb["date"]).all()


def test_mutant_window_looking_forward_is_caught(tmp_path, monkeypatch):
    """Мутант: признак rv_w0 — центрированное окно (видит цель): сравнение двух панелей с разным RV 2020 обязано это показать."""
    orig = data._add_targets

    def leaky(g):
        g = orig(g)
        g["rv_w0"] = g.groupby("ticker", sort=False)["rv"].transform(lambda s: s.rolling(5, center=True, min_periods=1).mean())
        return g

    monkeypatch.setattr(data, "_add_targets", leaky)
    base, pert = _frames(tmp_path, scale=1000.0)
    assert "rv_w0" in _no_leak(base, pert)


def test_rows_beyond_target_limit_never_read(tmp_path):
    base, pert = _frames(tmp_path, tail_scale=1e6)  # изменены только строки позже 2020-02-10
    assert _no_leak(base, pert) == [] and np.array_equal(base[1]["y"], pert[1]["y"]) and np.array_equal(base[1]["tp"], pert[1]["tp"])


@pytest.mark.parametrize("h", [1, 22])
def test_closed_pairs_equal_unextended_loader(tmp_path, h):
    """Известный ответ: пары с t⁺ ≤ 2019-12-30 — побитно те же, что даёт загрузка без цели из 2020 года (код В9-T19); новые строки — только хвост."""
    _write(tmp_path, _panel(TICK))
    with cut.source(tmp_path, target=False):
        old = data.pairs(data.load("dev", "diss"), h, "O").reset_index(drop=True)
    new = _load(tmp_path, h)[1]
    m = old.merge(new, on=["date", "ticker"], how="left", suffixes=("", "_n"), validate="one_to_one")
    assert m["y_n"].notna().all() and np.array_equal(m["y"], m["y_n"]) and np.array_equal(m["tp"], m["tp_n"])
    assert len(new) - len(old) == h * len(TICK) and (new.merge(old[["date", "ticker"]], how="left", indicator=True).query("_merge == 'left_only'")["tp"] > LAST).all()


def test_check_n_test():
    d = pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=252)})
    ok = pd.concat([d.assign(ticker=k) for k in range(17)], ignore_index=True)
    cut.check_n_test(ok)
    for bad in (ok.iloc[:-1], pd.concat([ok, ok.iloc[:1]]), ok.iloc[0:0]):
        with pytest.raises(cut.CutError):
            cut.check_n_test(bad)


# ---- чтение цели: предикат при чтении, столбцы, журнал, отказы ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("date32", [False, True])
def test_target_read_predicate_and_columns(tmp_path, date32):
    p = _write(tmp_path, _panel(TICK), date32=date32)
    log: list = []
    t = cut.read_target_ext(p, log=log)
    assert list(t.columns) == ["date", "ticker", "rv"] and t["date"].min() > LAST and t["date"].max() == TGT_LAST
    assert log[0]["target_only"] is True and log[0]["max_date"] == "2020-02-10" and cut.reads_problems(log) == []
    assert cut.reads_problems([{"file": "z", "target_only": True, "until": "2020-02-11", "max_date": "2020-02-12"}])
    assert cut.reads_problems([{"file": "z", "target_only": True, "until": "2020-03-01", "max_date": "2020-02-10"}])
    assert cut.reads_problems([{"file": "z", "until": "2020-02-11"}]), "обычное чтение позже 2019-12-31 — по-прежнему нарушение"


def test_check_target_and_check_pairs_refuse():
    cut.check_target(pd.DataFrame({"date": [TGT_LAST]}))
    with pytest.raises(cut.CutError):
        cut.check_target(pd.DataFrame({"date": [pd.Timestamp("2020-02-11")]}))
    ok = pd.DataFrame({"date": pd.to_datetime(["2019-12-30", "2018-05-04"]), "tp": pd.to_datetime(["2020-02-10", "2018-06-04"])})
    cut.check_pairs(ok)
    for bad in (ok.assign(tp=pd.to_datetime(["2020-02-11", "2018-06-04"])),            # цель позже 2020-02-10
                ok.assign(date=pd.to_datetime(["2019-12-31", "2018-05-04"])),            # строка панели позже 2019-12-30
                ok.assign(date=pd.to_datetime(["2019-12-30", "2018-05-04"]), tp=pd.to_datetime(["2020-02-10", "2020-01-10"]))):  # t⁺ 2020 у строки не 2019 года
        with pytest.raises(cut.CutError):
            cut.check_pairs(bad)
    with pytest.raises(cut.CutError):
        cut.check_panel(pd.DataFrame({"date": [pd.Timestamp("2020-01-15")]}))  # мутант: строки цели остались в панели


# ---- пары с t⁺ в 2020 году не закрыты ни на одну дату d ≤ 2019-12-30 (оценка слоёв, КЛ1) -------------------------------------------------------------------------
def _closing_case():
    d = pd.bdate_range("2018-06-01", LAST)
    tp = pd.DatetimeIndex(list(d[22:]) + [pd.Timestamp("2020-01-10") + pd.Timedelta(days=i) for i in range(22)])
    y = np.where(tp > LAST, 1e6, 1.0)  # цель хвоста — резко иная: любое её попадание в оценку сдвинет параметр
    return d.to_numpy("datetime64[ns]"), tp.to_numpy("datetime64[ns]"), y


def test_pairs_with_2020_tp_are_never_closed_on_2019_dates():
    date, tp, y = _closing_case()
    make, grid = (lambda v: np.ones(len(y)) * np.exp(v)), (0.0, 1.0, 3.0)
    full = Ly.pit(Ly.Pairs(date, tp, y), make, grid)
    n0 = int((tp <= LAST.to_datetime64()).sum())
    head = Ly.pit(Ly.Pairs(date[:n0], tp[:n0], y[:n0]), lambda v: np.ones(n0) * np.exp(v), grid)
    assert np.array_equal(full[:n0], head) and np.array_equal(full, np.r_[head, full[n0:]])
    mutant = Ly.pit(Ly.Pairs(date, date, y), make, grid)  # мутант: пара «закрыта» в день прогноза
    assert not np.array_equal(mutant, full)
    frozen = Ly.pit(calib.frozen_pairs(date, tp, y), make, grid)
    assert (frozen[date > cut.D_STAR.to_datetime64()] == frozen[date > cut.D_STAR.to_datetime64()][0]).all()


# ---- h22: кадр, якоря и рыночные ряды — по панели ≤ 2019-12-30; цель — по панели с целью -----------------------------------------------------------------------
def _tree22(root, scale=1.0, until="2020-03-31"):
    P = _panel(L22.TICKERS, until=until, scale=scale)[["date", "ticker", "rv"]]
    _write(root, P, L22.PANEL)
    S = P.sort_values(["ticker", "date"]).reset_index(drop=True)
    S["y"] = S.groupby("ticker", sort=False)["rv"].shift(-22)
    S = S[(S["date"] >= "2018-06-01") & (S["date"] <= LAST) & S["y"].notna()].assign(rv=lambda d: d["y"])
    rng = np.random.default_rng(3)
    for rel, k in [(h22.SAVED_F3, 0)] + [(h22.WG.MON_DEV.format(s), s) for s in L22.SEEDS]:
        _write(root, S[["date", "ticker", "rv"]].assign(f=np.exp(rng.normal(size=len(S)))), rel)
    return P


def _frame22(root, P):
    ext = cut.read_target_ext(root / L22.PANEL)
    Pc = P[P["date"] <= LAST]
    return h22.build_frame(root, Pc, None, None, ext)


def test_h22_frame_has_full_year_and_anchors_do_not_see_targets(tmp_path):
    Pa = _tree22(tmp_path / "a")
    Pb = _tree22(tmp_path / "b", scale=1000.0)
    Da, Db = _frame22(tmp_path / "a", Pa), _frame22(tmp_path / "b", Pb)
    n19 = (Da["date"].dt.year == 2019).sum()
    assert n19 == BD_2019 * len(L22.TICKERS) and Da["tp"].notna().all() and Da["tp"].max() <= TGT_LAST
    assert np.array_equal(Da[["am", "ag"]].to_numpy(), Db[["am", "ag"]].to_numpy(), equal_nan=True), "якоря зависят от RV после 2019-12-30"
    tailrows = Da["tp"] > LAST
    assert tailrows.sum() == 22 * len(L22.TICKERS) and not np.array_equal(Da.loc[tailrows, "y"], Db.loc[tailrows, "y"])
    assert np.array_equal(Da.loc[~tailrows, "y"], Db.loc[~tailrows, "y"])


def test_h22_frame_refuses_missing_target(tmp_path):
    P = _tree22(tmp_path, until="2020-03-31")
    ext = cut.read_target_ext(tmp_path / L22.PANEL)
    ext = ext[ext["date"] <= pd.Timestamp("2020-01-20")]  # цели последних сессий года не достают
    with pytest.raises(SystemExit):
        h22.build_frame(tmp_path, P[P["date"] <= LAST], None, None, ext)


# ---- разбор «странности»: вклад хвоста (t⁺ после 2019-12-30) в М17 и известный ответ --------------------------------------------------------------------------------
def _loss(n_head: int, n_tail: int, lh: float, lt: float, tickers: int = 17) -> pd.DataFrame:
    rows = []
    for k in range(tickers):
        d = pd.bdate_range("2019-01-01", periods=n_head + n_tail)
        tp = list(d[:n_head] + pd.Timedelta(days=1)) + [pd.Timestamp("2020-01-15") + pd.Timedelta(days=i) for i in range(n_tail)]
        rows.append(pd.DataFrame({"date": d, "ticker": f"T{k}", "tp": tp, "L": [lh] * n_head + [lt] * n_tail}))
    return pd.concat(rows, ignore_index=True)


def test_tail_decomposition_known_answer():
    from models_v2.gl3v.lgbm_t19 import tail
    r = tail.decompose(_loss(8, 2, 0.4, 1.4))
    assert r["n_rows"] == 170 and r["n_tail"] == 34 and r["mean_loss_tail"] == pytest.approx(1.4) and r["mean_loss_head"] == pytest.approx(0.4)
    assert r["m17"] == pytest.approx(0.8 * 0.4 + 0.2 * 1.4) and r["contrib_tail"] == pytest.approx(0.28) and r["contrib_head"] == pytest.approx(0.32)
    assert r["contrib_head"] + r["contrib_tail"] == pytest.approx(r["m17"], abs=1e-15)
    assert r["tp_min"] == "2020-01-15" and r["tp_max"] == "2020-01-16" and r["m17_head_only"] == pytest.approx(0.4) and r["tp_jan"] == 34 and r["tp_feb"] == 0
    sw = _loss(8, 2, 0.4, 1.4).assign(L=lambda d: d["L"].where(d["tp"] <= cut.LAST, 0.4))  # перепутанный знак/строки хвоста: хвост с потерей головы — вклад хвоста = 0,2·0,4
    assert tail.decompose(sw)["contrib_tail"] == pytest.approx(0.08)


def test_tail_by_date_shares():
    from models_v2.gl3v.lgbm_t19 import tail
    L = _loss(8, 2, 0.4, 1.4).assign(rv=1.0)
    g = tail.by_date(L)
    assert list(g["n"]) == [17, 17] and g["mean_loss"].tolist() == [1.4, 1.4] and g["share"].sum() == pytest.approx(1.0)
    assert tail.by_date(_loss(5, 0, 0.4, 0.0).assign(rv=1.0)).empty


def test_tail_decomposition_no_tail_and_zero_loss():
    from models_v2.gl3v.lgbm_t19 import tail
    r = tail.decompose(_loss(10, 0, 0.3, 0.0))
    assert r["n_tail"] == 0 and r["contrib_tail"] == 0.0 and r["m17"] == pytest.approx(0.3) and np.isnan(r["mean_loss_tail"])
    with pytest.raises(ValueError):
        tail.decompose(_loss(10, 0, 0.3, 0.0).iloc[0:0])


def test_seed_aggregation_geo_series_vs_mean_of_losses():
    """h1: М17 — QLIKE ряда геометрического среднего зёрен (`lgbm_h1a.metrics.geo`, ворота, ITOG); по потерям зёрен (h5) — иначе: на разных зёрнах ряд ниже среднего потерь (Йенсен)."""
    from models_v2.gl3v.lgbm_t19 import score
    a, b = _frame(0.5), _frame(2.0)
    q = lambda f: 1 / f - np.log(1 / f) - 1  # noqa: E731
    assert score.m17(score.loss_rows([a, b], "loss"))[0] == pytest.approx((q(0.5) + q(2.0)) / 2)
    assert score.m17(score.loss_rows([a, b], "geo"))[0] == pytest.approx(q(1.0))  # геометрическое среднее 0,5 и 2 = 1: потеря 0
    assert score.m17(score.loss_rows([a, a], "geo"))[0] == pytest.approx(score.m17(score.loss_rows([a], "geo"))[0])  # одинаковые зёрна: свёртки совпадают
    with pytest.raises(ValueError):
        score.loss_rows([a, b], "mean")


def _frame(f_mult: float, n: int = 20, tickers: int = 17) -> pd.DataFrame:
    d = pd.bdate_range("2019-01-09", periods=n)
    return pd.concat([pd.DataFrame({"date": d, "ticker": f"T{k}", "rv": 1.0, "f": f_mult}) for k in range(tickers)], ignore_index=True)


def test_itog_check_tolerance_and_sign():
    from models_v2.gl3v.lgbm_t19 import tail
    assert tail.matches(0.270262468, 0.270262468) and tail.matches(0.2702624684, 0.270262468) and not tail.matches(0.2702634, 0.270262468)
    assert not tail.matches(float("nan"), 0.27) and not tail.matches(0.27, float("nan"))
