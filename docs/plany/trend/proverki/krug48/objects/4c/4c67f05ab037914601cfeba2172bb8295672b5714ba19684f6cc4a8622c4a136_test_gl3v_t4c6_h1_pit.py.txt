"""Р5-C6H1, G5/G9: PIT признаков (порча баров после d), PIT поправки (порча пар t⁺ после границы), граница чтения баров ≤ 2025-12-31."""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_stage as ST
from models_v2.gl3v.t4c6 import h1_feat as FE, h1_walk as W
from models_v2.gl3v.t4c6.h1_syn import make_bars, make_panel

PKG = Path(FE.__file__).parent
COLS = ["q", "xG", "rv", "n", "i", "nbar", "rr", "rvc"]


def future_broken_bars(allb: pd.DataFrame, D: pd.Timestamp) -> pd.DataFrame:
    """Бары дат > D испорчены (цены ×1,7 — и разрыв, и размах)."""
    m = allb["begin"].dt.normalize() > D
    out = allb.copy()
    out.loc[m, ["open", "high", "low", "close"]] = allb.loc[m, ["open", "high", "low", "close"]].to_numpy() * 1.7
    return out


def test_features_of_day_d_ignore_bars_after_d():
    allb = make_bars(260, seed=2, evening=True)
    days = pd.DatetimeIndex(sorted(allb["begin"].dt.normalize().unique()))
    D = days[200]
    f0 = FE.ticker_features(allb, "X").set_index("date")
    f1 = FE.ticker_features(future_broken_bars(allb, D), "X").set_index("date")
    k = f0.index <= D
    assert k.sum() >= 150
    for c in COLS:
        a, b = f0.loc[k, c].to_numpy(float), f1.loc[k, c].to_numpy(float)
        assert np.array_equal(a, b, equal_nan=True), c
    assert not np.allclose(f0.loc[~k, "q"].to_numpy(float), f1.loc[~k, "q"].to_numpy(float), equal_nan=True)  # порча действительно видна позже


def test_features_equal_on_truncated_bars():
    """Усечение файла на D не меняет признаки дат ≤ D (кроме D: бары вечера D могли быть отрезаны — здесь вечера нет)."""
    allb = make_bars(260, seed=4)
    D = pd.Timestamp(sorted(allb["begin"].dt.normalize().unique())[210])
    f0 = FE.ticker_features(allb, "X").set_index("date")
    f1 = FE.ticker_features(allb[allb["begin"] < D + pd.Timedelta(days=1)], "X").set_index("date")
    for c in COLS:
        assert np.array_equal(f0.loc[:D, c].to_numpy(float), f1.loc[:D, c].to_numpy(float), equal_nan=True), c


def month_rows(fr, E):
    """Строки следующего за E месяца (E — последний день месяца)."""
    return ((fr["date"] > E) & (fr["date"] <= E + pd.offsets.MonthEnd(1))).to_numpy()


def corrected(fr, feat, steps=None):
    out, _ = W.run_step("N1", fr, feat, fr["lf"].to_numpy(float), steps or ST.steps_of(fr))
    return out


def test_walk_ignores_pairs_closed_after_boundary():
    """Порча y пар с t⁺ > E (E — конец месяца) не меняет поправку на строках следующего месяца: пул — t⁺ ≤ E."""
    fr, feat = make_panel(n_days=700, n_tick=6, seed=21)
    E = pd.Timestamp("2019-12-31")
    bad = fr.assign(y=np.where(fr["tp"] > E, fr["y"] * 3.0, fr["y"]))
    m = month_rows(fr, E)
    assert m.sum() > 50
    assert np.array_equal(corrected(fr, feat)[m], corrected(bad, feat)[m])
    later = ((fr["date"] > E + pd.offsets.MonthEnd(2))).to_numpy()
    assert not np.allclose(corrected(fr, feat)[later], corrected(bad, feat)[later])  # а дальше порча законно входит в пул


def test_walk_ignores_future_feature_values():
    """Порча x на датах > E не меняет поправку на строках следующего месяца (нормировка μ, s — по пулу, не по выборке)."""
    fr, feat = make_panel(n_days=700, n_tick=6, seed=22)
    E = pd.Timestamp("2019-12-31")
    bad = feat.assign(q=np.where(feat["date"] > E, feat["q"] * 5.0 + 3.0, feat["q"]))
    # строки месяца E+1 имеют date > E: их собственный x портится, поэтому сравниваем при испорченном x только пула — через x_of на дате ≤ E
    m = month_rows(fr, E)
    x0, x1 = W.x_of("N1", fr, feat), W.x_of("N1", fr, bad)
    pool = (fr["tp"] <= E).to_numpy() & (fr["date"] <= E).to_numpy()
    assert np.array_equal(x0[pool], x1[pool]) and not np.array_equal(x0[m], x1[m])
    steps = ST.steps_of(fr)
    zt0, zt1 = W.ztilde(fr, steps, x0), W.ztilde(fr, steps, x1)
    # μ, s месяца M — только по пулу: z̃ испорченной строки = (x_bad − μ)/s с теми же μ, s
    mu, sd = x0[pool].mean(), x0[pool].std(ddof=1)
    r = np.flatnonzero(m & np.isfinite(zt1))[0]
    assert abs(zt1[r] - np.clip((x1[r] - mu) / sd, -4, 4)) < 0.05
    assert np.isfinite(zt0[r])


def test_read_bars_limit_and_clip(tmp_path, monkeypatch):
    b = make_bars(40, seed=1, start="2025-12-01")
    b2 = make_bars(40, seed=1, start="2026-01-15")
    pd.concat([b, b2], ignore_index=True).to_parquet(tmp_path / "ZZZ.parquet")
    monkeypatch.setattr(FE.M, "BARS", tmp_path)
    with pytest.raises(data.ScopeError):
        FE.read_bars("ZZZ", pd.Timestamp("2026-03-02"))
    r = FE.read_bars("ZZZ", pd.Timestamp("2025-12-20"))
    assert r["begin"].max() < pd.Timestamp("2025-12-21") and len(r) > 0
    assert FE.read_bars("ZZZ")["begin"].max() < pd.Timestamp("2026-01-01")


def test_package_hygiene_no_roll_and_size():
    for p in PKG.glob("h1_*.py"):
        src = p.read_text()
        assert len(src.splitlines()) <= 300, p.name
        calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Attribute) and n.attr == "roll"]
        assert not calls, f"{p.name}: np.roll"
    assert not (PKG / "h5_x").exists()
