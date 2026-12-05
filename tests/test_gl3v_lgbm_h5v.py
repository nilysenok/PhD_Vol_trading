"""Лист В16-RVI5 (`models_v2/gl3v/lgbm_h5v`): синтетика + мутанты. Сети и реальных данных нет (обучения — на малой синтетической панели)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import shift as H1S
from models_v2.gl3v.lgbm_h5b import market, train as T5
from models_v2.gl3v.lgbm_h5v import checks, ext, fit, sdvig, spec, tables, tail
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.upr8 import gbm

TICKERS = list(data.TICKERS)


def synth_sources(seed: int = 5, start: str = "2013-12-02", end: str = "2020-12-31") -> dict:
    """Ряды-источники с реальной структурой дат: RVI, IMOEX — будни; курс ЦБ — вт…сб (нет понедельников); VIX, OVX, Brent — будни без 3 % строк (праздники США)."""
    rng = np.random.default_rng(seed)
    bd = pd.bdate_range(start, end)
    usd = pd.DatetimeIndex([d for d in pd.date_range(start, end) if d.dayofweek in (1, 2, 3, 4, 5)])

    def walk(idx, base, vol):
        return pd.Series(base * np.exp(np.cumsum(rng.normal(0, vol, len(idx)))), index=idx)

    def holes(s):
        return s.drop(s.index[rng.random(len(s)) < 0.03])

    lo = walk(bd, 1500.0, 0.005)
    return {"RVI": pd.DataFrame({"close": walk(bd, 25.0, 0.03)}), "IMOEX": pd.DataFrame({"high": lo * 1.01, "low": lo * 0.99}),
            "USD": pd.DataFrame({"rub_per_usd": walk(usd, 60.0, 0.004)}), "VIX": pd.DataFrame({"value": holes(walk(bd, 15.0, 0.04))}),
            "OVX": pd.DataFrame({"value": holes(walk(bd, 30.0, 0.04))}), "BRENT": pd.DataFrame({"value": holes(walk(bd, 80.0, 0.02))})}


def synth_world(end: str = "2020-12-31", seed: int = 3) -> fit.World:
    """17 бумаг, будни 2014-06-09…end; rv_pit = rv — AR(1) в логах; пары h5: y = rv через 5 строк бумаги; признаки блоков — из синтетических источников."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-09", end)
    parts = []
    for k, t in enumerate(TICKERS):
        z = np.zeros(len(dates))
        for i in range(1, len(dates)):
            z[i] = 0.8 * z[i - 1] + rng.normal(0, 0.3)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv_pit": np.exp(-8 + 0.1 * k + z)})
        d["rv"], d["y"], d["tp"] = d["rv_pit"], d["rv_pit"].shift(-5), pd.Series(dates).shift(-5)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    pr = P[P["y"].notna()].reset_index(drop=True)
    X15 = rng.normal(size=(len(pr), 15))
    X15[:, 0] = np.log(pr["rv_pit"].to_numpy())
    y = np.log(pr["y"].to_numpy() + core.EPS)
    T = ext.feature_table(P, synth_sources())
    mask = ((pr["ticker"] == "IRAO") & (pr["date"] >= "2014-12-12")).to_numpy() & (np.cumsum(((pr["ticker"] == "IRAO") & (pr["date"] >= "2014-12-12")).to_numpy()) <= 23)
    return fit.World(None, P=P, pr=pr, X15=X15, y=y, T=T, mask=mask)


@pytest.fixture(scope="module")
def W():
    return synth_world()


# ---- чтение: предикат даты, sha, формат ----------------------------------------------------------------------------------------
def write_vix(tmp_path, rows: list) -> None:
    (tmp_path / "fred_VIXCLS.csv").write_text("date,value\n" + "\n".join(rows) + "\n")


def test_read_series_drops_rows_after_cut_and_never_reads_2026(tmp_path):
    write_vix(tmp_path, ["2021-12-30,20.5", "2021-12-31,21.0", "2022-01-03,99.0", "2026-03-02,77.0", "2026-05-01,88.0"])
    s = ext.read_series("VIX", tmp_path)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2021-12-30", "2021-12-31"] and s["value"].max() == 21.0
    assert spec.NEVER == pd.Timestamp("2026-03-02")
    with pytest.raises(SystemExit):
        ext.read_series("VIX", tmp_path, cut=pd.Timestamp("2026-03-02"))  # граница не раньше запретной — отказ
    write_vix(tmp_path, ["2021-12-30,20.5", "30.12.2021,1.0"])
    with pytest.raises(SystemExit):
        ext.read_series("VIX", tmp_path)  # дата не ISO — предикат обошёлся бы строкой


def test_read_series_refuses_duplicates_and_nonpositive_and_keeps_blank_as_nan(tmp_path):
    write_vix(tmp_path, ["2020-01-02,10", "2020-01-02,11"])
    with pytest.raises(SystemExit):
        ext.read_series("VIX", tmp_path)
    write_vix(tmp_path, ["2020-01-02,10", "2020-01-03,-1"])
    with pytest.raises(SystemExit):
        ext.read_series("VIX", tmp_path)
    write_vix(tmp_path, ["2020-01-02,10", "2020-01-03,."])
    assert np.isnan(ext.read_series("VIX", tmp_path).loc["2020-01-03", "value"])


def test_sha_check_parses_annotated_lines_and_catches_changed_file(tmp_path):
    lines = []
    for name, (fn, *_r) in spec.SERIES.items():
        (tmp_path / fn).write_text(f"x,{name}\n")
        lines.append(f"{hashlib.sha256((tmp_path / fn).read_bytes()).hexdigest()}  {fn}  rows=1  first=2014  last=2025")
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(lines))
    assert ext.sha_problems(tmp_path) == []
    (tmp_path / "iss_RVI_history.csv").write_text("x,changed\n")
    assert ext.sha_problems(tmp_path) == ["iss_RVI_history.csv: sha256 не совпал"]


# ---- выравнивание PIT ---------------------------------------------------------------------------------------------------------
def test_shift1_takes_last_row_strictly_before_d_and_mutant_le_is_different():
    s = pd.Series([1.0, 2.0, np.nan, 4.0], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]))
    d = pd.DatetimeIndex(pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07", "2020-01-08"]))
    assert np.array_equal(ext.shift1(s, d), [np.nan, 1.0, 2.0, 2.0, 4.0], equal_nan=True)  # 02.01 — нет раньше; 06.01 (пусто) → последняя непустая
    assert np.array_equal(ext.asof_le(s, d), [1.0, 2.0, 2.0, 4.0, 4.0])  # мутант «≤ d» берёт значение дня d
    assert np.array_equal(ext.staleness(s, d), [np.nan, 1.0, 3.0, 4.0, 1.0], equal_nan=True)


def test_cbr_rate_for_monday_comes_from_saturday_row():
    s = pd.Series([60.0, 61.0], index=pd.to_datetime(["2019-01-12", "2019-01-15"]))  # суббота (курс на сб–пн), вторник
    mon = pd.DatetimeIndex(pd.to_datetime(["2019-01-14", "2019-01-15"]))
    assert np.array_equal(ext.asof_le(s, mon), [60.0, 61.0]) and np.isnan(ext.same_day(s, mon)[0])


def test_premium_known_answer_and_wrong_units_are_caught():
    """Постоянная дневная дисперсия v: RVI = 100·√(252·v) ⇒ премия 0; потеря 0,5 или ln 100 даёт не ноль."""
    v = 4e-4
    dates = pd.bdate_range("2015-01-05", "2016-06-30")
    P = pd.concat([pd.DataFrame({"date": dates, "ticker": t, "rv_pit": v, "rv": v}) for t in TICKERS], ignore_index=True)
    R = synth_sources(start="2014-12-01", end="2016-06-30")
    R["RVI"] = pd.DataFrame({"close": 100.0 * np.sqrt(252 * v)}, index=pd.bdate_range("2014-12-01", "2016-06-30"))
    T = ext.feature_table(P, R)
    assert np.nanmax(np.abs(T["prem22"].to_numpy())) < 1e-9 and np.nanmax(np.abs(T["prem5"].to_numpy())) < 1e-9
    assert np.nanmax(np.abs(T["lnrvi"].to_numpy() - (0.5 * np.log(v) + spec.ANN))) < 1e-9  # ln RVI = 0,5·ln v + ln(100√252)
    assert abs(np.log(100.0) - spec.ANN) > 1.0 and abs(0.5 * np.log(252.0)) > 1.0


def pit_problems(W_, n: int = 8) -> list:
    R = synth_sources()
    return sdvig.truncation_problems(W_.P, R, W_.T, n=n, table_fn=ext.feature_table)


def test_truncation_finds_nothing_in_clean_features_and_catches_three_mutants(W, monkeypatch):
    assert pit_problems(W) == []
    leaky = lambda s, dates: ext.asof_le(s, dates)  # noqa: E731  мутант: значение дня d вместо «строго раньше»
    monkeypatch.setattr(ext, "shift1", leaky)
    T = ext.feature_table(W.P, synth_sources())
    bad = sdvig.truncation_problems(W.P, synth_sources(), T, n=8, table_fn=ext.feature_table)
    assert {"vix1", "ovx1", "brent5"} <= set(bad)
    monkeypatch.undo()
    monkeypatch.setattr(ext, "own_rows", lambda s, k, how: s.rolling(k, min_periods=k, center=True).mean() if how == "mean" else s.shift(-k) - s)  # окно правее строки
    T = ext.feature_table(W.P, synth_sources())
    bad = sdvig.truncation_problems(W.P, synth_sources(), T, n=8, table_fn=ext.feature_table)
    assert {"drvi5", "imx_r5", "imx_r22"} <= set(bad)
    monkeypatch.undo()
    monkeypatch.setattr(market, "_align", lambda S: S.shift(-1))  # реализованная часть премии берётся на день d+1
    T = ext.feature_table(W.P, synth_sources())
    bad = sdvig.truncation_problems(W.P, synth_sources(), T, n=8, table_fn=ext.feature_table)
    assert {"prem5", "prem22"} <= set(bad)


def test_features_before_x_do_not_change_when_sources_after_x_are_corrupted(W):
    X = pd.Timestamp("2018-06-01")
    R = synth_sources()
    for n in R:
        R[n] = R[n].assign(**{c: np.where(R[n].index > X, R[n][c] * 50.0, R[n][c]) for c in R[n].columns})
    T2 = ext.feature_table(W.P, R)
    old = W.T.index <= X
    assert np.allclose(W.T[old].to_numpy(), T2[old].to_numpy(), equal_nan=True, atol=0) and not np.allclose(W.T.to_numpy(), T2.to_numpy(), equal_nan=True)


# ---- Д1 ------------------------------------------------------------------------------------------------------------------------
def d1_world(shift_leak: int):
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2015-01-05", periods=1500)
    m = pd.Series(np.zeros(len(dates)), index=dates)
    for i in range(1, len(dates)):
        m.iloc[i] = 0.9 * m.iloc[i - 1] + rng.normal()
    P = pd.concat([pd.DataFrame({"date": dates, "ticker": t, "rv": np.exp(m.to_numpy() + rng.normal(0, 0.1, len(dates)))}) for t in TICKERS], ignore_index=True)
    pr = P.assign(y=P["rv"])
    x = (m.shift(-shift_leak) + rng.normal(0, 0.3, len(dates))).rename("lnrvi")  # shift_leak = 1: значение дня d содержит день d+1
    return P, pr, x.to_frame()


def test_d1_blocks_planted_leak_and_passes_clean_series():
    for leak, ok in ((0, True), (1, False)):
        P, pr, T = d1_world(leak)
        df = sdvig.table(P, pr, T)
        a = df[(df["форма"] == "уровень") & df["цель"].str.startswith("А")].iloc[0]
        assert bool(a["ok"]) is ok and (a["argmax k"] == 0 if ok else a["argmax k"] == 1)
        assert bool(df["проходит"].all()) is ok and (sdvig.blocked(pd.DataFrame({"признак": ["lnrvi"], "в расчёт": [ok]})) == ([] if ok else ["lnrvi"]))


def test_d1_verdict_tolerance_is_noise_not_a_blanket():
    flat = {-2: 0.30, -1: 0.31, 0: 0.30, 1: 0.32}
    assert sdvig.verdict(flat, 1900)["ok"]  # превышение 0,02 < шума 2/√n ≈ 0,046
    assert not sdvig.verdict({-2: 0.1, -1: 0.2, 0: 0.2, 1: 0.45}, 1900)["ok"]
    assert sdvig.verdict({-2: 0.5, -1: 0.4, 0: 0.3, 1: 0.2}, 1900)["ok"]  # пик в прошлом — не заглядывание
    assert not sdvig.verdict({-2: np.nan, -1: 0.4, 0: 0.3, 1: 0.2}, 1900)["ok"]


# ---- вложение, блоки, контроль, исключение IRAO --------------------------------------------------------------------------------
def test_blocks_exclude_failed_d1_and_have_declared_sizes():
    assert spec.D1_BLOCKED == ("prem5",) and not set(spec.D1_BLOCKED) & set(spec.BLOCK_B) and set(spec.BLOCK_B) <= set(spec.FEATS_ALL)
    assert len(spec.BLOCK_A) == 4 and len(spec.BLOCK_B) == 11 and spec.BLOCK_A == spec.BLOCK_B[:4] and spec.N_MODELS == 72
    assert set(spec.CONTROL.values()) | set(spec.XWORLD.values()) <= set(spec.CONFIGS)


def test_matrix_shapes_nan_kept_and_shift_control_changes_block(W):
    X0, XA, XB = (W.matrix(spec.CONFIGS[c]) for c in ("B0", "H5-25", "H5-26"))
    assert X0.shape[1] == 15 and XA.shape[1] == 19 and XB.shape[1] == 26 and np.array_equal(XA[:, :15], X0) and np.isnan(XB[:, 15:]).any()
    Z = ext.attach(W.pr, W.T, spec.BLOCK_A)
    XS = W.matrix(spec.CONFIGS["H5-25.S"])
    assert np.array_equal(XS[:, :15], X0) and not np.array_equal(XS[:, 15:], XA[:, 15:], equal_nan=True) and np.array_equal(XA[:, 15:], Z, equal_nan=True)
    assert H1S.problems(W.pr, Z, XS[:, 15:], spec.LAG) == []


def test_block_is_attached_by_date_d_not_t_plus(W):
    Z = ext.attach(W.pr, W.T, ("lnrvi",))[:, 0]
    d = W.pr["date"].iloc[400]
    row = W.pr.index[W.pr["date"] == d][0]
    assert Z[row] == W.T.loc[d, "lnrvi"] or (np.isnan(Z[row]) and np.isnan(W.T.loc[d, "lnrvi"]))
    by_tp = W.pr[["tp"]].rename(columns={"tp": "date"}).merge(W.T[["lnrvi"]], left_on="date", right_index=True, how="left")["lnrvi"].to_numpy()
    assert not np.array_equal(by_tp, Z, equal_nan=True)  # мутант «подключение по t⁺» даёт иное


def test_step_without_block_equals_lgb_fit_model_bitwise_and_mask_only_in_x_world(W):
    sp, A, seed = T5.gf_spec(), 2019, 42
    out = {c: fit.step(spec.CONFIGS[c], W, A, seed) for c in ("B0", "B0X", "H5-25", "H5-25X")}
    m0, _, _ = gbm.lgb_fit_model(W.pr, W.X15, W.y, A, sp, seed, T5.lgb_cfg())
    te = W.pr.index[W.pr["date"].dt.year.isin([2019, 2020])].to_numpy()
    assert np.array_equal(np.sort(out["B0"]["test"]["f"].to_numpy()), np.sort(eng._pred(m0, W.X15, te)))
    assert out["B0"]["meta"]["n_excluded"] == 0 and out["H5-25"]["meta"]["n_excluded"] == 0 and out["B0X"]["meta"]["n_excluded"] == 23 == out["H5-25X"]["meta"]["n_excluded"]
    assert out["H5-25"]["meta"]["n_inputs"] == 19 and out["B0"]["meta"]["n_inputs"] == 15 and out["B0"]["meta"]["n_trees"] == 175
    assert not np.allclose(out["B0"]["test"]["f"], out["B0X"]["test"]["f"]) and not np.allclose(out["B0"]["test"]["f"], out["H5-25"]["test"]["f"])


def test_key_depends_on_block_control_and_exclusion():
    ks = {c: fit.key_of(cfg, 42, 2019, "d", "c") for c, cfg in spec.CONFIGS.items()}
    assert len(set(ks.values())) == len(ks)  # мутант «ключ без состава блока / контроля / исключения» дал бы совпадения
    assert fit.key_of(spec.CONFIGS["B0"], 42, 2019, "d1", "c") != fit.key_of(spec.CONFIGS["B0"], 42, 2019, "d2", "c")


# ---- ансамбль, порядок, граница dev, хвост -------------------------------------------------------------------------------------
def frame(f):
    d = pd.bdate_range("2019-01-01", periods=len(f))
    return pd.DataFrame({"date": d, "ticker": "AFLT", "rv": 1.0, "tp": d, "f": np.asarray(f, float)})


def test_row_raw_ensemble_is_geometric_mean_of_base_and_stage():
    e = tables.row_raw([frame([4.0, 1.0])], tables.ROWS[1], [frame([1.0, 4.0])])[0]
    assert np.allclose(e["f"], [2.0, 2.0]) and tables.row_raw([frame([4.0])], tables.ROWS[0], [frame([1.0])])[0]["f"].iloc[0] == 4.0


def test_order_check_catches_changed_card_and_early_training_file(tmp_path):
    doc, out = tmp_path / "doc", tmp_path / "out"
    doc.mkdir()
    out.mkdir()
    lines = []
    for cid, fn in checks.REG_IDS.items():
        (doc / fn).write_text(f"карточка {cid}")
        lines.append(f"| {cid} | `{fn}` | {hashlib.sha256((doc / fn).read_bytes()).hexdigest()} | 2099-01-01 00:00:00 MSK |")
    (doc / "REGISTR.md").write_text("\n".join(lines))
    assert checks.order_problems(doc, out) == []
    (doc / "H5-25.md").write_text("изменена")
    (out / "B0.h5.s42.a2017.abc.json").write_text("{}")
    bad = checks.order_problems(doc, out)
    assert any("H5-25.md" in b for b in bad) and any("раньше регистрации" in b for b in bad)


def test_guard_refuses_feature_table_after_dev_and_reads_only_allowed_files():
    late = pd.DataFrame({"x": [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2022-01-03")]))
    assert any("позже границы dev" in b for b in checks.guard_problems(late))
    ok = [{"file": str(spec.EXT / "iss_RVI_history.csv")}, {"file": "/x/features_all.parquet"}]
    assert checks.reads_problems(ok) == []
    assert checks.reads_problems([{"file": str(spec.EXT / "fred_VXEEMCLS.csv")}]) != [] and checks.reads_problems([{"file": "/x/VOROTA_REZULTAT.csv"}]) != []


def staged(g_c: float, g_m: float):
    """Кадры одного зерна: 5 дат декабря 2019 × 17 бумаг (85 строк хвоста, t⁺ в январе 2020) + строка 2018; F = G = прогноз."""
    d = pd.to_datetime(["2019-12-23", "2019-12-24", "2019-12-25", "2019-12-26", "2019-12-27"])
    rows = [{"date": x, "ticker": t, "rv": 1.0, "tp": pd.Timestamp("2020-01-09"), "f": 1.0} for x in d for t in TICKERS]
    rows.append({"date": pd.Timestamp("2018-06-01"), "ticker": "AFLT", "rv": 1.0, "tp": pd.Timestamp("2018-06-08"), "f": 1.0})
    f = pd.DataFrame(rows).sort_values(["date", "ticker"]).reset_index(drop=True)
    g = np.where(f["ticker"] == "MTLR", g_m, g_c)
    return f.assign(F=g, G=g)


def test_tail_describe_known_answer_common_level_and_own_part_of_mtlr():
    base = [staged(1.0, 1.0)]
    cand = [staged(np.e ** 0.5, np.e ** 0.2)]
    d = tail.describe(base, cand)
    assert d["строк хвоста"] == 85 and d["дат"] == 5
    common = (16 * 0.5 + 0.2) / 17
    assert np.isclose(d["общий уровень даты: ср. ln(G кандидата / G базы)"], common) and np.isclose(d["множитель общего уровня"], np.exp(common))
    assert np.isclose(d["MTLR: ср. ln(G кандидата / G базы)"], 0.2) and np.isclose(d["MTLR: собственная часть (минус общая)"], 0.2 - common)
    assert np.isclose(d["MTLR: ср. ln(RV/G), база"], 0.0) and np.isclose(d["MTLR: ср. ln(RV/G), кандидат"], -0.2)
    with pytest.raises(ValueError):
        tail.describe([staged(1.0, 1.0).iloc[:-20]], [staged(2.0, 2.0).iloc[:-20]])  # не 85 строк хвоста
