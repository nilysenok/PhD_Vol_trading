"""Р5-C6H5, G2: семь признаков RB — известный ответ, PIT (мутант 1), пропуск рынка без заполнения (мутант 2)."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c6 import h5_feat as F, h5_syn as SY

D = 60


@pytest.fixture(scope="module")
def panel():
    return SY.make_panel(n_tick=14, n_days=D, seed=3)


def test_known_answer_hand_computed(panel):
    """Признаки на строке i = 40 бумаги T00 против ручного счёта по сырым рядам."""
    p = panel
    f = F.features(p)
    a = p[p["ticker"] == "T00"].reset_index()
    i = 40
    rv, cl = a["rv"].to_numpy(), a["close"].to_numpy()
    w, m, w5 = rv[i - 4:i + 1].mean(), rv[i - 21:i + 1].mean(), rv[i - 9:i - 4].mean()
    row = f.loc[a.loc[i, "index"]]
    assert row["shape_wm"] == pytest.approx(np.log(w / m), abs=1e-12)
    assert row["d_rvw"] == pytest.approx(np.log(w / w5), abs=1e-12)
    assert row["lev_w"] == pytest.approx(min(np.log(cl[i] / cl[i - 5]), 0.0), abs=1e-12)
    rsv, jp = a["rsv_neg"].to_numpy(), a["jump"].to_numpy()
    assert row["rsv_share"] == pytest.approx(rsv[i - 4:i + 1].sum() / rv[i - 4:i + 1].sum(), abs=1e-12)
    assert row["jump_share"] == pytest.approx(jp[i - 4:i + 1].sum() / rv[i - 4:i + 1].sum(), abs=1e-12)
    M = p.pivot(index="date", columns="ticker", values="rv").mean(axis=1).to_numpy()
    assert row["mkt_wm"] == pytest.approx(np.log(M[i - 4:i + 1].mean() / M[i - 21:i + 1].mean()), abs=1e-12)
    assert row["rel_mkt"] == pytest.approx(np.log(w / M[i - 4:i + 1].mean()), abs=1e-12)
    assert f.loc[a.loc[i, "index"], "lev_w"] <= 0.0


def pit_leaks(fn, p, d_idx=40):
    """True, если признаки на датах ≤ d изменились после порчи всех значений строго позже d."""
    d = np.sort(p["date"].unique())[d_idx]
    q = p.copy()
    late = q["date"] > d
    for c in ("rv", "close", "rsv_neg", "jump"):
        q.loc[late, c] = q.loc[late, c] * 3.7 + 1.0
    a, b = fn(p), fn(q)
    keep = (p["date"] <= d).to_numpy()
    return not np.array_equal(a[keep].to_numpy(float), b[keep].to_numpy(float), equal_nan=True)


def test_pit_no_leak_honest(panel):
    assert not pit_leaks(F.features, panel)


def _leak_next_day(p, min_mkt=F.MIN_MKT):
    """Мутант 1: RV и close дня d + 1 вместо d (сдвиг назад внутри бумаги)."""
    q = p.copy()
    g = q.groupby("ticker", sort=False)
    for c in ("rv", "close", "rsv_neg", "jump"):
        q[c] = g[c].shift(-1)
    return F.features(q, min_mkt)


def test_mutant1_next_day_in_features_caught(panel):
    assert pit_leaks(_leak_next_day, panel)


def test_market_incomplete_gives_nan_without_fill(panel):
    """На даты, где наблюдений рынка < 12, признаки 6 и 7 — NaN (и пока в окнах 5/22 дат есть такая дата); значения не протягиваются."""
    p = panel.copy()
    bad = np.sort(p["date"].unique())[35]
    drop = p[(p["date"] == bad) & (p["ticker"].isin([f"T{k:02d}" for k in range(5)]))].index
    f = F.features(p.drop(drop))
    dts = p.drop(drop)["date"]
    days = np.sort(p["date"].unique())
    near = days[35:35 + 5]
    far = days[35 + 22:35 + 24]
    assert f.loc[dts.isin(near), ["rel_mkt", "mkt_wm"]].isna().all().all()
    assert f.loc[dts.isin(near[:1]), "mkt_wm"].isna().all()
    assert f.loc[dts.isin(far), "mkt_wm"].notna().all()
    assert f.loc[dts.isin(far), "rel_mkt"].notna().all()


def test_mutant2_ffill_of_market_caught(panel, monkeypatch):
    """Мутант 2: пропуск рынка заполнен `ffill` — тест неполного рынка падает на мутанте."""
    def market_ffill(p, min_mkt=F.MIN_MKT):
        rv = p["rv"].where(p["rv"] > 0)
        wide = rv.groupby([p["date"], p["ticker"]]).first().unstack("ticker").sort_index()
        m = wide.mean(axis=1).where(wide.notna().sum(axis=1) >= min_mkt).ffill()
        return pd.DataFrame({"M": m, "Mw": m.rolling(5, min_periods=5).mean(), "Mm": m.rolling(22, min_periods=22).mean()})

    monkeypatch.setattr(F, "market", market_ffill)
    with pytest.raises(AssertionError):
        test_market_incomplete_gives_nan_without_fill(panel)


def test_nonpositive_rv_gives_nan_not_filled(panel):
    p = panel.copy()
    k = p.index[(p["ticker"] == "T01")][30]
    p.loc[k, "rv"] = 0.0
    f = F.features(p)
    assert np.isnan(f.loc[k, ["shape_wm", "rel_mkt"]].to_numpy(float)).all()


def test_ticker_rows_order_independent(panel):
    """Порядок строк панели не влияет на значения (внутри бумаги упорядочивание по дате)."""
    sh = panel.sample(frac=1.0, random_state=1)
    a, b = F.features(panel), F.features(sh).loc[panel.index]
    assert np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True)


def test_dev_guard_missing_columns(panel):
    with pytest.raises(ValueError):
        F.features(panel.drop(columns=["jump"]))
    with pytest.raises(ValueError):
        F.features(pd.concat([panel, panel.iloc[:3]]))
