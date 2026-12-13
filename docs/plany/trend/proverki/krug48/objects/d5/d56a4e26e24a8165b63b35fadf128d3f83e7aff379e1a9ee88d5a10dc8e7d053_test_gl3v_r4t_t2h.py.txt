"""Р3-TST4: `t2h` — калибровка по зёрнам, запись ряда КЛ2 (`simp.save_cal`), признаки диагностики HYDR (`hydr_feat`). Синтетика; реестр и ряды — в tmp; мутанты — копии модулей в scratchpad."""
from __future__ import annotations

import types

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t2h import cal, hydr_feat, simp
from models_v2.gl3v.upr import spec as S
from tests.test_gl3v_r4t_util import mutant

N = 150


def frame(seed: int, scale: float = 0.2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.bdate_range("2018-01-01", periods=N)
    return pd.DataFrame({"date": d, "ticker": "AAA", "rv": np.exp(np.random.default_rng(0).normal(0, 0.5, N)), "f": np.exp(rng.normal(0, scale, N))})


def tp_panel(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"date": df["date"], "ticker": df["ticker"], "tp": df["date"].shift(-1).fillna(df["date"].iloc[-1] + pd.Timedelta(days=1))})


@pytest.fixture
def tp(monkeypatch):
    base = frame(0)
    monkeypatch.setattr(cal, "tp_of", lambda h: tp_panel(base))
    return base


def test_each_seed_is_calibrated_by_its_own_closed_pairs(tp):
    """Ряды зёрен различаются → множители различаются; мутант «множитель первого зерна всем» даёт одинаковые."""
    a, b = frame(1, 0.2), frame(2, 0.6)
    fa, fb = cal.calibrate([a, b], 1, "KL2")
    ka, kb = (fa["f"] / a["f"]).to_numpy(), (fb["f"] / b["f"]).to_numpy()
    assert not np.allclose(ka[130:], kb[130:])
    m = mutant("models_v2/gl3v/t2h/cal.py", "first_seed", ("k = pit.factor(m, variant)", "k = FIRST.setdefault('k', pit.factor(m, variant))"),
               ("_TP: dict = {}", "_TP: dict = {}\nFIRST: dict = {}"))
    m.tp_of = lambda h: tp_panel(frame(0))
    ma, mb = m.calibrate([a, b], 1, "KL2")
    assert np.allclose((ma["f"] / a["f"]).to_numpy(), ka) and not np.allclose((mb["f"] / b["f"]).to_numpy()[130:], kb[130:]), "мутант отличим: второе зерно получило чужой множитель"


def test_calibrated_frame_keeps_rv_and_only_scales_f(tp):
    a = frame(1)
    out = cal.calibrate([a], 1, "KL2")[0]
    assert list(out.columns) == ["date", "ticker", "rv", "f"] and np.array_equal(out["rv"], a["rv"]) and (out["f"] > 0).all()


# ---------- simp.save_cal ----------

@pytest.fixture
def savecal(tmp_path, monkeypatch, tp):
    frames = [frame(s) for s in range(len(S.SEEDS))]
    state = types.SimpleNamespace(frames=frames)
    monkeypatch.setattr(simp, "series", types.SimpleNamespace(load=lambda uid, h, out: state.frames))
    return state, tmp_path


def test_save_cal_writes_series_once_and_does_not_touch_identical_file(savecal):
    st, out = savecal
    simp.save_cal(out)
    paths = [simp.cal_path(s, out) for s in S.SEEDS]
    assert all(p.exists() for p in paths) and not list(out.glob("*.tmp"))
    mt = [p.stat().st_mtime_ns for p in paths]
    simp.save_cal(out)
    assert [p.stat().st_mtime_ns for p in paths] == mt, "готовый ряд с тем же содержимым перезаписан"
    d = pd.read_parquet(paths[0])
    assert list(d.columns) == ["date", "ticker", "y", "F", "c"] and (d["F"] > 0).all()


def test_save_cal_refuses_overwrite_with_other_content_and_mutant_overwrites(savecal, monkeypatch):
    st, out = savecal
    simp.save_cal(out)
    p = simp.cal_path(S.SEEDS[0], out)
    before = p.read_bytes()
    st.frames = [frame(s + 10) for s in range(len(S.SEEDS))]
    with pytest.raises(SystemExit, match="перезапись запрещена"):
        simp.save_cal(out)
    assert p.read_bytes() == before
    m = mutant("models_v2/gl3v/t2h/simp.py", "overwrite", ("if not pd.read_parquet(p).equals(new):", "if False:"))
    monkeypatch.setattr(m, "series", simp.series)
    m.save_cal(out)  # мутант не отказывает (честный код — SystemExit выше): молча оставляет прежний ряд при новых входах
    assert p.read_bytes() == before


# ---------- hydr_feat ----------

def cx_of(days: int = 5):
    """Две бумаги: признак `m` общий (рыночный), `s` — свой у каждой; 2017–2021 фон, январь 2022 — окно шока."""
    d = list(pd.bdate_range("2017-01-02", "2021-12-31"))[::40] + list(pd.bdate_range("2022-01-03", periods=days))
    rows = []
    for t, k in (("A", 0.0), ("B", 5.0)):
        for i, x in enumerate(d):
            rows.append((x, t, float(i % 3), k + (i % 4) * (1.0 if x.year <= 2021 else 10.0)))
    df = pd.DataFrame(rows, columns=["date", "ticker", "m", "s"])
    return types.SimpleNamespace(X=df[["m", "s"]].to_numpy(), cols=["m", "s"], ticker=df["ticker"].to_numpy(), date=df["date"].dt.strftime("%Y-%m-%d").to_numpy(), year=df["date"].dt.year.to_numpy())


def test_market_wide_marks_only_features_equal_across_tickers():
    cx = cx_of()
    df = pd.DataFrame({"date": cx.date, "ticker": cx.ticker})  # признак m = номер даты: одинаков у обеих бумаг в дату
    df["m"] = df.groupby("date").ngroup().astype(float)
    cx.X[:, 0] = df["m"].to_numpy()
    assert hydr_feat.market_wide(cx, ["m", "s"]) == ["m"]
    mut = mutant("models_v2/gl3v/t2h/hydr_feat.py", "le2", ("if nu[c] <= 1]", "if nu[c] <= 2]"))
    assert mut.market_wide(cx, ["m", "s"]) == ["m", "s"], "мутант отличим: «свой» признак принят за рыночный"


def test_zscores_reference_is_own_ticker_2017_2021_and_ignores_2022_values():
    cx = cx_of()
    z = hydr_feat.zscores(cx, ["s"])
    from models_v2.gl3v.t2h import hydr
    win = pd.DataFrame({"date": pd.to_datetime(cx.date), "ticker": cx.ticker, "s": cx.X[:, 1]})
    ref = win[win["date"].dt.year <= 2021].groupby("ticker")["s"].agg(["mean", "std"])
    w = win[win["date"].between(*hydr.SHOCK_D)].groupby("ticker")["s"].mean()
    want = (w - ref["mean"]) / ref["std"]
    assert np.allclose(z["s"].to_numpy(), want.loc[z.index].to_numpy())
    cx2 = cx_of()
    cx2.X[cx2.year == 2022, 1] *= 3.0
    assert np.allclose(hydr_feat.zscores(cx2, ["s"])["s"], (3.0 * w - ref["mean"]).loc[z.index] / ref["std"].loc[z.index]), "опорные среднее и σ не должны зависеть от значений 2022"
