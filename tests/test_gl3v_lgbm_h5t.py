"""Лист В18-H5TURN (`models_v2/gl3v/lgbm_h5t`): синтетика + мутанты. Сети и реальных данных нет (панель и бары подменяются синтетикой; обучения — на малой синтетической панели)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_h5t import __main__ as cli, checks, feat, fit, spec, tables
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.upr8 import gbm

TICKERS = list(data.TICKERS)
DATES = pd.bdate_range("2014-06-09", "2020-12-31")
BARS: dict = {}


def synth_panel(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for k, t in enumerate(TICKERS):
        n = len(DATES)
        rv = np.exp(-8 + 0.1 * k + rng.normal(0, 0.3, n))
        pos = rv * rng.uniform(0.3, 0.7, n)
        parts.append(pd.DataFrame({"date": DATES, "ticker": t, "close": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), "rv": rv, "rsv_pos": pos, "rsv_neg": rv - pos}))
        r = np.random.default_rng(100 + k)
        val = np.exp(r.normal(15, 0.5, n))
        BARS[t] = pd.DataFrame({"date": DATES, "O": 100 * np.exp(r.normal(0, 0.01, n)), "Cb": 100 * np.exp(r.normal(0, 0.01, n)), "val": val, "med": val / 50, "lh": r.uniform(0.05, 0.2, n), "an": r.integers(0, 3, n).astype(float)})
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


PANEL = synth_panel()


def patch(mp) -> None:
    """Подмена чтения панели и баров r8feat синтетикой (с той же границей: панель date ≤ cut, бары date < cut)."""
    FT = feat.ft()
    mp.setattr(FT, "read_panel", lambda cut=FT.K.CUT: PANEL[PANEL["date"] <= cut].reset_index(drop=True))
    mp.setattr(FT, "bar_days", lambda t, cut=FT.BAR_CUT: BARS[t][BARS[t]["date"] < cut].reset_index(drop=True))


@pytest.fixture(scope="module")
def W():
    mp = pytest.MonkeyPatch()
    patch(mp)
    Z = feat.build()
    mp.undo()
    P = PANEL.assign(rv_pit=PANEL["rv"])
    P["y"], P["tp"] = P.groupby("ticker")["rv"].shift(-5), P.groupby("ticker")["date"].shift(-5)
    pr = P[P["y"].notna()].reset_index(drop=True)
    X15 = np.random.default_rng(5).normal(size=(len(pr), 15))
    X15[:, 0] = np.log(pr["rv_pit"].to_numpy())
    return fit.World(P, pr, X15, np.log(pr["y"].to_numpy() + 1e-10), Z)


# ---- определения признаков (импорт r8feat без правки): известный ответ ------------------------------------------------------------
def test_turn5_and_onsh22_known_answer_by_hand(monkeypatch):
    patch(monkeypatch)
    F = feat.ft().raw()
    t, i = "AFLT", 400
    q, b = PANEL[PANEL["ticker"] == t].reset_index(drop=True), BARS[t]
    f = F[F["ticker"] == t].reset_index(drop=True)
    v = b["val"].to_numpy()
    assert np.isclose(f.loc[i, "turn5"], np.log(v[i - 4:i + 1].mean() / v[i - 65:i + 1].mean()))
    on2 = np.log(b["O"].to_numpy()[1:] / b["Cb"].to_numpy()[:-1]) ** 2  # on2[j] — день j + 1
    s = slice(i - 22, i)
    assert np.isclose(f.loc[i, "onsh22"], on2[s].sum() / (on2[s] + q["rv"].to_numpy()[i - 21:i + 1]).sum())


def test_controls_are_neighbor_and_lag_252_by_hand(W):
    Z = W.Z.sort_values(["ticker", "date"]).reset_index(drop=True)
    d = pd.Timestamp("2018-03-15")
    for k in (0, 5, 16):
        t, nb = TICKERS[k], TICKERS[(k + 1) % 17]
        a = Z[(Z["ticker"] == t) & (Z["date"] == d)].iloc[0]
        assert a["zn_turn5"] == Z[(Z["ticker"] == nb) & (Z["date"] == d)]["zt_turn5"].iloc[0]
        own = Z[Z["ticker"] == t].reset_index(drop=True)
        j = own.index[own["date"] == d][0]
        assert a["zs_onsh22"] == own.loc[j - 252, "zt_onsh22"]


def test_z_tilde_has_zero_mean_by_date_and_early_rows_are_empty(W):
    Z = W.Z
    ok = Z.groupby("date")["zt_turn5"].agg(["count", "mean"]).query("count >= 12")
    assert np.abs(ok["mean"]).max() < 1e-12
    first = Z.loc[Z["zt_turn5"].notna(), "date"].min()
    assert first > DATES[300] and Z.loc[Z["date"] < DATES[250], "zt_turn5"].isna().all()  # 66 баров + 250 значений z


# ---- PIT: усечение, мутанты ----------------------------------------------------------------------------------------------------
POINTS = (pd.Timestamp("2016-09-30"), pd.Timestamp("2018-03-30"))


def test_truncation_changes_nothing_for_real_code_and_catches_lead_mutant(monkeypatch):
    patch(monkeypatch)
    res = feat.pit_problems(POINTS)
    assert feat.pit_ok(res) and all(v == 0.0 for k, v in res.items() if k.startswith("реальный")) and all(v > 0 for k, v in res.items() if k.startswith("мутант"))


def test_truncation_catches_non_pit_standardization_mutant(monkeypatch):
    patch(monkeypatch)
    FT = feat.ft()

    def leaky(F, names=FT.NAMES):  # z по ВСЕЙ выборке (среднее и sd с будущим), а не расширяющееся
        F = F.sort_values(["ticker", "date"]).reset_index(drop=True)
        Z, g = F[["date", "ticker"]].copy(), F.groupby("ticker", sort=False)
        for c in names:
            z = ((F[c] - g[c].transform("mean")) / g[c].transform("std")).clip(-4, 4)
            Z["z_" + c], Z["zt_" + c] = z, z - z.groupby(F["date"]).transform("mean")
        return Z

    monkeypatch.setattr(FT, "standardize", leaky)
    res = feat.pit_problems(POINTS)
    assert not feat.pit_ok(res) and any(v > 0 for k, v in res.items() if k.startswith("реальный"))


def test_feature_build_refuses_cut_after_dev_and_never_reads_2026():
    for late in (spec.NEVER, pd.Timestamp("2022-01-03")):
        with pytest.raises(SystemExit):
            feat.build(cut=late)
    assert spec.NEVER == pd.Timestamp("2026-03-02") and spec.CUT == pd.Timestamp("2021-12-31")


def test_table_refuses_cache_after_dev_cut(tmp_path):
    p = tmp_path / "ZT.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2021-12-30"), pd.Timestamp("2022-01-03")], "ticker": "AFLT", "zt_turn5": [0.1, 0.2]}).to_parquet(p)
    with pytest.raises(SystemExit):
        feat.table(p)


# ---- подключение, матрицы, ключ -------------------------------------------------------------------------------------------------
def test_attach_by_date_and_ticker_not_by_tp_and_refuses_duplicate_keys(W):
    Z = W.Z.assign(v=np.arange(len(W.Z), dtype=float))
    a = feat.attach(W.pr, Z, ["v"])[:, 0]
    key = {(d, t): v for d, t, v in zip(Z["date"], Z["ticker"], Z["v"])}
    assert all(a[i] == key[(W.pr["date"].iloc[i], W.pr["ticker"].iloc[i])] for i in (0, 1000, 20000))
    by_tp = W.pr[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(Z[["date", "ticker", "v"]], on=["date", "ticker"], how="left")["v"].to_numpy()
    assert not np.array_equal(by_tp, a, equal_nan=True)  # мутант «подключение по t⁺» даёт иное
    with pytest.raises(Exception):
        feat.attach(W.pr, pd.concat([Z, Z.iloc[:1]]), ["v"])


def test_matrix_shapes_nan_kept_and_controls_use_other_columns(W):
    X0, X50, X52 = (fit.matrix(spec.CONFIGS[c], W) for c in ("B0", "H5-50", "H5-52"))
    assert X0.shape[1] == 15 and X50.shape[1] == 16 and X52.shape[1] == 17 and np.array_equal(X50[:, :15], X0) and np.isnan(X50[:, 15:]).any()
    assert np.array_equal(X52[:, 15], X50[:, 15], equal_nan=True)  # первый добавленный столбец — тот же turn5
    assert spec.input_cols(spec.CONFIGS["H5-52.N"]) == ["zn_turn5", "zn_onsh22"] and spec.input_cols(spec.CONFIGS["H5-50.S"]) == ["zs_turn5"] and spec.input_cols(spec.CONFIGS["B0"]) == []
    for c in ("H5-50.N", "H5-50.S", "H5-52.N", "H5-52.S"):
        Xc = fit.matrix(spec.CONFIGS[c], W)
        assert np.array_equal(Xc[:, :15], X0) and not np.array_equal(Xc[:, 15], X50[:, 15], equal_nan=True)


def test_cover_table_counts_known_empty_rows(W):
    Z = W.Z.assign(zt_turn5=np.where(W.Z["date"] < "2015-06-01", np.nan, 1.0), zt_onsh22=1.0)
    T = tables.cover_table(W._replace(Z=Z))
    n = int((W.pr["date"] < "2015-06-01").sum())
    a = T[(T["признак"] == "zt_turn5") & (T["срез"] == "пары dev, все")].iloc[0]
    assert a["пусто"] == n and a["строк"] == len(W.pr) and T[T["признак"] == "zt_onsh22"]["пусто"].sum() == 0 and n > 0
    assert T[(T["признак"] == "zt_turn5") & (T["срез"] == "оценка 2017")]["пусто"].iloc[0] == 0


def test_key_depends_on_stage_control_cols_and_data():
    ks = {c: fit.key_of(cfg, 42, 2019, "d", "c") for c, cfg in spec.CONFIGS.items()}
    assert len(set(ks.values())) == len(ks) and spec.N_MODELS == 63
    assert fit.key_of(spec.CONFIGS["B0"], 42, 2019, "d1", "c") != fit.key_of(spec.CONFIGS["B0"], 42, 2019, "d2", "c")
    assert fit.key_of(spec.CONFIGS["H5-50"], 42, 2019, "d", "c") != fit.key_of(spec.CONFIGS["H5-50"], 43, 2019, "d", "c")


def test_step_without_input_equals_lgb_fit_model_bitwise_and_inputs_change_forecast(W):
    A, seed = 2019, 42
    out = {c: fit.step(spec.CONFIGS[c], W, fit.matrix(spec.CONFIGS[c], W), A, seed) for c in ("B0", "H5-50", "H5-52")}
    m0, _, _ = gbm.lgb_fit_model(W.pr, W.X15, W.y, A, T5.gf_spec(), seed, T5.lgb_cfg())
    te = W.pr.index[W.pr["date"].dt.year.isin([2019, 2020])].to_numpy()
    assert np.array_equal(np.sort(out["B0"]["test"]["f"].to_numpy()), np.sort(eng._pred(m0, W.X15, te)))
    assert [out[c]["meta"]["n_inputs"] for c in out] == [15, 16, 17] and out["B0"]["meta"]["n_trees"] == 175 and out["B0"]["meta"]["n_excluded"] == 0
    assert not np.allclose(out["B0"]["test"]["f"], out["H5-50"]["test"]["f"])


# ---- ансамбль, порядок, граница dev, CLI ------------------------------------------------------------------------------------------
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
    (doc / "H5-50.md").write_text("изменена")
    (out / "B0.h5.s42.a2017.abc.json").write_text("{}")
    bad = checks.order_problems(doc, out)
    assert any("H5-50.md" in b for b in bad) and any("раньше регистрации" in b for b in bad)


def test_guard_and_reads_checks_are_alive():
    late = pd.DataFrame({"date": [pd.Timestamp("2022-01-03")]})
    assert any("позже границы dev" in b for b in checks.guard_problems(late))
    ok = [{"file": "/x/features_all.parquet"}, {"file": "/x/bars_10m_full/MTLR.parquet"}, {"file": str(spec.OUT / "ZT.parquet")}]
    assert checks.reads_problems(ok) == []
    assert checks.reads_problems([{"file": "/x/VOROTA_REZULTAT.csv"}]) != [] and checks.reads_problems([{"file": "/x/GF175_add_s42.parquet"}]) != []


def test_cli_refuses_gate_and_full_and_unknown():
    for a in (["--gate", "--data-root", "x"], ["--full", "--data-root", "x", "--status"], ["--data-root", "x", "--bogus"]):
        assert cli.main(a) == 2
    assert cli.parse(["--data-root", "r", "--fit", "H5-50", "--budget", "3"]) == ("--fit", "H5-50", "r", 180.0)
