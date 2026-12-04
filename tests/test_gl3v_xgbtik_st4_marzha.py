"""xgbtik st4 (Т9, опорный уровень): base_margin на синтетике с известным ответом.

Тождество: модель с нулём деревьев / нулевыми листьями возвращает ровно base_margin. Правило замены (x ≤ 0, пропуск, inf) — перебором.
Шум-0 панель: цель = опорный признак своего дня t, поэтому верная ячейка даёт ŷ = ln(x_t) без ошибки (QLIKE и s² равны нулю).
Экстраполяция: цель = ln(x_t) + шум, в прогнозном году x в 10 раз выше исторического максимума — с опорой прогноз на новом уровне, без неё — нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import cell, consts, store
from models_v2.gl3v.xgbtik import st4_cell as C
from models_v2.gl3v.xgbtik import st4_stages as S

S.register()
COLS = ["rv_d", "rv_w", "rv_m", "jump"]
OPORA = {"d": "rv_d", "n": "rv_w", "m": "rv_m"}
EPS = consts.EPS


def jan(y):
    return pd.Timestamp(y, 1, 1)


def spanel(tickers=("AAA", "BBB", "CCC"), start="2014-06-09", end="2020-12-31", seed=5, target="rv_w", noise=0.0, hit=None):
    """Панель: rv_d, rv_w, rv_m, jump > 0 (у каждой бумаги свой уровень); y{h} = target_t · exp(шум) — RV дня t+h, tp{h} — дата цели."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    parts = []
    for k, t in enumerate(tickers):
        n = len(dates)
        f = {c: np.exp(rng.normal(0.4 * k, 0.4, n)) for c in COLS}
        parts.append(pd.DataFrame({"date": dates, "ticker": t, **f}))
    df = pd.concat(parts, ignore_index=True)
    if hit is not None:
        df = hit(df)
    by = df.groupby("ticker", sort=False)
    base = df[target] * np.exp(rng.normal(0, noise, len(df))) if noise else df[target]
    for h in (1, 5, 22):
        tp = by["date"].shift(-h)
        df[f"tp{h}"] = tp
        df[f"y{h}"] = base.where(tp.notna())
    return df


def tune(df, stage, ticker="BBB", h=5, year=2018, ns=H.TEST_NS, cellmod=C):
    return cellmod.tune_cell(df, stage, ticker, h, year, COLS, H.GRID, 1, ns)


def common(df, stage, ticker="BBB", h=5, year=2018, cellmod=C):
    curves = {t: [[0, 2, 1.0], [1, 4, 0.5]] for t in ("AAA", "BBB", "CCC")}
    return cellmod.common_cell(df, stage, ticker, h, year, COLS, H.GRID, curves, 1, True)


def test_stage_table():
    assert len(S.ST4) == 18
    assert S.ST4["T9d_a"] == ("OWN", "d", None) and S.ST4["T9n_b"] == ("X122", "n", None) and S.ST4["T9m_v"] == ("ALL", "m", None)
    assert S.ST4["T6_9n_a"] == ("OWN", "n", "T9n_a") and S.ST4["T6_9m_v"][2] == "T9m_v"
    assert S.CHAINS == {"d": ("rv_d", "rv_w", "rv_m"), "n": ("rv_w", "rv_m"), "m": ("rv_m",)}
    assert consts.STAGES["T9n_a"] == ("OWN", False, None) and consts.STAGES["T6_9m_v"] == ("ALL", False, None)
    assert S.stages_for("a") == ["T9n_a", "T9d_a", "T9m_a", "T6_9n_a", "T6_9d_a", "T6_9m_a"]
    assert S.stages_for("b", "m,d")[:2] == ["T9m_b", "T9d_b"]


def test_stage_inputs_keep_anchor_among_23():
    names = [c for c in consts.OWN_NAMES] + [f"ext{i}" for i in range(211)]
    for st in ("T9d_a", "T9n_a", "T9m_a"):
        cols = S.cols_of(st, names)
        assert len(cols) == 23 and S.CHAINS[S.ST4[st][1]][0] in cols
    assert len(S.cols_of("T9n_v", names)) == 234


def test_margin_rule_known_answer():
    df = pd.DataFrame({"rv_d": [2.0, 0.0, np.nan, np.nan, -1.0, np.inf, 0.0, 5.0],
                       "rv_w": [3.0, 5.0, 0.0, np.nan, 4.0, 7.0, np.nan, np.nan],
                       "rv_m": [4.0, 6.0, 8.0, 9.0, -2.0, 1.0, 0.0, 3.0]})
    fb = -7.5
    for key, chain in S.CHAINS.items():
        got = C.margin(df, chain, fb)
        for i, row in df.iterrows():
            exp = fb
            for c in chain:
                if np.isfinite(row[c]) and row[c] > 0:
                    exp = float(np.log(row[c]))
                    break
            assert got[i] == pytest.approx(exp), (key, i)
    assert np.isfinite(C.margin(df, S.CHAINS["d"], fb)).all()


def test_zero_trees_return_exactly_base_margin():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.random((60, 3)), columns=["a", "b", "c"])
    bm = rng.normal(size=60)
    for y in (rng.normal(size=60), bm):
        dm = C._dm(X, ["a", "b", "c"], y.astype(np.float32), bm)
        b0 = C._train(H.GRID[0], dm, 0, 1)
        np.testing.assert_array_equal(b0.predict(dm), bm.astype(np.float32))
    b5 = C._train(H.GRID[0], C._dm(X, ["a", "b", "c"], bm.astype(np.float32), bm), 5, 1)  # цель = маржа: градиент 0, листья 0
    np.testing.assert_allclose(b5.predict(C._dm(X, ["a", "b", "c"], None, bm)), bm.astype(np.float32), atol=1e-6)


@pytest.mark.parametrize("o", ["d", "n", "m"])
def test_noise_free_tune_cell_is_exactly_the_anchor(o):
    df = spanel(target=OPORA[o])
    out, meta = tune(df, f"T9{o}_a")
    assert set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(2018).all() and len(out) == meta["n_test"] > 100
    np.testing.assert_allclose(out["yhat"], out["y"], atol=1e-4)
    assert meta["qlike_val_best"] < 1e-8 and meta["s2_tr"] < 1e-8 and meta["s2_val"] < 1e-8
    assert all(q < 1e-8 for _, _, q in meta["qlike_val"]) and meta["opora"] == o


@pytest.mark.parametrize("o", ["d", "n", "m"])
def test_noise_free_common_cell_is_exactly_the_anchor(o):
    df = spanel(target=OPORA[o])
    out, meta = common(df, f"T6_9{o}_a")
    np.testing.assert_allclose(out["yhat"], out["y"], atol=1e-4)
    assert meta["qlike_val_best"] < 1e-8 and meta["s2_tr"] < 1e-8 and meta["s2_val"] < 1e-8 and meta["common"]


def test_margin_is_own_ticker_same_date():
    df = spanel(target="rv_w")
    out, _ = tune(df, "T9n_a", ticker="CCC")
    own = df[df["ticker"] == "CCC"].set_index("date")["rv_w"]
    assert set(out["ticker"]) == {"CCC"}
    np.testing.assert_allclose(out["yhat"], np.log(own.loc[out["date"]].to_numpy()), atol=1e-4)


def test_fallback_is_mean_ln_rv_of_final_train_and_replacement_share():
    def blank(d):
        d.loc[d["ticker"] == "BBB", COLS[:3]] = np.nan  # у BBB все три опоры пропущены → маржа = среднее ln RV обучения
        return d
    df = spanel(target="jump", hit=blank)
    df["trend"] = np.arange(len(df)) / len(df)
    df["y5"] = df["y5"] * np.exp(5 * df.groupby("ticker")["trend"].transform(lambda s: s - s.min()))  # нестационарная цель
    out, meta = tune(df, "T9d_a", year=2018)
    d = df[(df["ticker"] == "BBB") & df["y5"].notna()]
    brute = float(np.mean([np.log(v + EPS) for v, tp in zip(d["y5"], d["tp5"]) if tp < jan(2018)]))
    assert meta["fallback_final"] == pytest.approx(brute, abs=1e-9)
    assert meta["share_replaced_final"] == 1.0 and meta["bm_mean_final"] == pytest.approx(brute, abs=1e-9)


def test_scale_meta_equal_means_when_anchor_is_target():
    df = spanel(target="rv_d")
    _, meta = tune(df, "T9d_a")
    assert meta["bm_mean_final"] == pytest.approx(meta["y_mean_final"], abs=1e-6) and meta["share_replaced_final"] == 0.0


def test_extrapolation_with_anchor_follows_new_level_without_does_not():
    def hit(d):  # в прогнозном году 2019 опоры в 10 раз выше исторического максимума
        up = d["date"] >= jan(2019)
        d.loc[up, COLS] = d.loc[up, COLS].to_numpy() * 10 * d.loc[~up, COLS].max().max() / d.loc[up, COLS].min().min()
        return d
    df = spanel(tickers=("AAA",), end="2019-12-31", target="rv_d", noise=0.1, hit=hit)
    hist_max = np.log(df.loc[df["date"] < jan(2019), "rv_d"].max())
    ns = (20, 40)
    out, _ = C.tune_cell(df, "T9d_a", "AAA", 1, 2019, COLS, H.GRID, 1, ns)
    base, _ = cell.run_cell(df, "T3a", "AAA", 1, 2019, COLS, H.GRID, 1, ns)
    assert out["y"].mean() > hist_max + 2.0  # новый уровень действительно далеко за историей
    assert abs((out["yhat"] - out["y"]).mean()) < 0.3
    assert (base["yhat"] - base["y"]).mean() < -1.5 and base["yhat"].max() < hist_max + 0.8


def test_key_depends_on_anchor_and_code_includes_st4_files(tmp_path):
    ctx = {"matrix": "m", "grid": "g", "code": "c", "cols": list(consts.OWN_NAMES)}
    k = {s: S.key(ctx, s, "SBER", 5, 2018, tmp_path) for s in ("T9d_a", "T9n_a", "T9m_a", "T9n_b")}
    assert len(set(k.values())) == 4
    assert S.key({**ctx, "code": "c2"}, "T9n_a", "SBER", 5, 2018, tmp_path) != k["T9n_a"]
    assert S.CODE_FILES == ("st4_stages.py", "st4_cell.py", "st2_cell.py") and store.code_sha() != S.code_sha()
