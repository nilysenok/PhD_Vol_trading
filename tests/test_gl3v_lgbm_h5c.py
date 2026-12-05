"""Лист В15-H5X (`models_v2/gl3v/lgbm_h5c`): синтетика + мутанты. Сети и реальных данных нет (обучения — на малой синтетической панели)."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h1a import shift as H1S
from models_v2.gl3v.lgbm_h5b import market, train as T5
from models_v2.gl3v.lgbm_h5c import checks, fit, har, inputs, rows, spec
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.upr8 import gbm

TICKERS = list(data.TICKERS)


def synth_world(end: str = "2020-12-31", seed: int = 3) -> inputs.World:
    """17 бумаг, будни 2014-06-09…end; rv_pit — AR(1) в логах; пары h5: y = rv через 5 строк бумаги."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-06-09", end)
    parts = []
    for k, t in enumerate(TICKERS):
        z = np.zeros(len(dates))
        for i in range(1, len(dates)):
            z[i] = 0.8 * z[i - 1] + rng.normal(0, 0.3)
        d = pd.DataFrame({"date": dates, "ticker": t, "rv_pit": np.exp(-8 + 0.1 * k + z)})
        d["y"], d["tp"] = d["rv_pit"].shift(-5), pd.Series(dates).shift(-5)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    pr = P[P["y"].notna()].reset_index(drop=True)
    X15 = rng.normal(size=(len(pr), 15))
    X15[:, 0] = np.log(pr["rv_pit"].to_numpy())  # один информативный вход
    y = np.log(pr["y"].to_numpy() + core.EPS)
    F = pr[["date", "ticker"]].assign(vol20=rng.normal(size=len(pr)), vol60=rng.normal(size=len(pr)), lx=rng.normal(size=len(pr)), lx5=rng.normal(size=len(pr)))
    return inputs.World(P, pr, X15, y, F)


@pytest.fixture(scope="module")
def W():
    return synth_world()


def pairs_of(pr: pd.DataFrame, n: int = 23) -> pd.DataFrame:
    d = pr[(pr["ticker"] == spec.DEFECT_TICKER) & (pr["date"] >= "2014-12-12")]["date"].iloc[:n]
    return pd.DataFrame({"ticker": spec.DEFECT_TICKER, "date": d.to_numpy()})


# ---- признаки h1: по дате d ------------------------------------------------------------------------------------------------
def attach_problems(fn) -> list:
    """Значение строки — признак дня d (не t⁺); порча таблицы после даты X не меняет строк d ≤ X."""
    d = pd.bdate_range("2019-01-01", periods=12)
    F = pd.DataFrame({"date": d, "ticker": "AFLT", "lx": np.arange(12.0)})
    pr = pd.DataFrame({"date": d[:6], "ticker": "AFLT", "tp": d[5:11]})
    bad = [] if np.array_equal(fn(pr, F, ["lx"])[:, 0], np.arange(6.0)) else ["не значение дня d"]
    F2 = F.assign(lx=np.where(F["date"] > d[5], F["lx"] * 1000, F["lx"]))
    return bad + ([] if np.array_equal(fn(pr, F2, ["lx"]), fn(pr, F, ["lx"])) else ["порча после X меняет строки ≤ X"])


def attach_by_tplus(pr, F, names):
    m = pr[["tp", "ticker"]].rename(columns={"tp": "date"}).merge(F[["date", "ticker"] + list(names)], on=["date", "ticker"], how="left")
    return m[list(names)].to_numpy(float)


def test_attach_by_date_d_and_mutant_by_tplus_is_caught():
    assert attach_problems(inputs.H1F.attach) == []
    assert attach_problems(attach_by_tplus) != []


def test_shift_control_changes_values_keeps_ticker_multiset(W):
    Z, S = inputs.extra_matrix(W.pr, W.F, spec.VOL, None), inputs.extra_matrix(W.pr, W.F, spec.VOL, "S")
    assert not np.array_equal(Z, S)
    assert H1S.problems(W.pr, Z, S, spec.LAG) == []


# ---- маска IRAO ------------------------------------------------------------------------------------------------------------
def test_defect_mask_marks_only_listed_irao_rows(W):
    p = pairs_of(W.pr)
    m = inputs.defect_mask(W.pr, p)
    assert int(m.sum()) == 23 and set(W.pr.loc[m, "ticker"]) == {"IRAO"}
    assert set(W.pr.loc[m, "date"]) == set(p["date"])
    by_date_only = W.pr["date"].isin(p["date"]).to_numpy()  # мутант: маска по дате без бумаги — 17× больше строк
    assert int(by_date_only.sum()) > int(m.sum())


def test_defect_mask_refuses_missing_wrong_count_and_eval_window(W):
    p = pairs_of(W.pr)
    with pytest.raises(SystemExit):
        inputs.defect_mask(W.pr, p.iloc[:22])
    with pytest.raises(SystemExit):
        inputs.defect_mask(W.pr, p.assign(date=p["date"] + pd.Timedelta(days=1)))  # выходные: пар нет в панели
    late = W.pr[(W.pr["ticker"] == "IRAO") & (W.pr["date"] >= "2017-02-01")]["date"].iloc[:23]
    with pytest.raises(SystemExit):
        inputs.defect_mask(W.pr, pd.DataFrame({"ticker": "IRAO", "date": late.to_numpy()}))


def test_fit_rows_drops_masked_pairs_and_nests_without_mask(W):
    sp = T5.gf_spec()
    p = pairs_of(W.pr)
    m = inputs.defect_mask(W.pr, p)
    none = np.zeros(len(W.pr), bool)
    for A in spec.ANCHORS[:2]:
        full, k0 = fit.fit_rows(W.pr, A, sp, none)
        keep, k1 = fit.fit_rows(W.pr, A, sp, m)
        assert np.array_equal(full, eng.make_split(W.pr, A, sp)[0]) and k0 == 0
        assert k1 == 23 and not m[keep].any() and len(keep) == len(full) - 23 and np.isin(keep, full).all()


# ---- HAR ---------------------------------------------------------------------------------------------------------------------
def har_world():
    rng = np.random.default_rng(1)
    n = 140
    rows_ = [pd.DataFrame({"ticker": t, "date": pd.bdate_range("2016-01-04", periods=n)}) for t in TICKERS]
    pr = pd.concat(rows_, ignore_index=True)
    Z = rng.normal(size=(len(pr), 3))
    coef = {t: np.array([0.1 * k, 0.5, 0.2 + 0.01 * k, -0.1]) for k, t in enumerate(TICKERS)}
    y = np.concatenate([coef[t][0] + Z[(pr["ticker"] == t).to_numpy()] @ coef[t][1:] for t in TICKERS])
    return pr, Z, y, coef


def test_har_recovers_known_coefficients_per_ticker():
    pr, Z, y, coef = har_world()
    fit_all = np.arange(len(pr))
    got = har.fits(pr, Z, y, fit_all)
    for t in TICKERS:
        assert np.allclose(got[t][0], coef[t], atol=1e-10)
    assert np.allclose(har.predict(pr, Z, got), y, atol=1e-10)


def test_har_uses_only_fit_rows_and_mutant_with_later_rows_is_caught():
    pr, Z, y, _ = har_world()
    fit_rows_ = np.where(pr["date"] < "2016-06-01")[0]
    y2 = np.where(pr["date"] >= "2016-06-01", y + 100.0, y)  # порча цели после границы шага
    a, b = har.fits(pr, Z, y, fit_rows_), har.fits(pr, Z, y2, fit_rows_)
    assert all(np.array_equal(a[t][0], b[t][0]) for t in TICKERS)
    assert np.array_equal(har.init_score(pr, Z, y, fit_rows_), har.init_score(pr, Z, y2, fit_rows_))  # опора всех строк зависит только от строк шага
    bad =har.fits(pr, Z, y2, np.arange(len(pr)))  # мутант: МНК и на строках после границы
    assert not all(np.allclose(a[t][0], bad[t][0]) for t in TICKERS)


def test_har_foreign_uses_neighbor_coefficients_on_own_inputs():
    pr, Z, y, _ = har_world()
    c = har.fits(pr, Z, y, np.arange(len(pr)))
    own, alien = har.predict(pr, Z, c), har.predict(pr, Z, c, foreign=True)
    t = "AFLT"
    ix = np.where(pr["ticker"] == t)[0]
    b = c[inputs.neighbor(t)][0]
    assert inputs.neighbor("VTBR") == "AFLT" and np.allclose(alien[ix], b[0] + Z[ix] @ b[1:])
    assert not np.allclose(own, alien)


def test_har_missing_window_falls_back_to_mean_and_few_rows_refused():
    pr, Z, y, _ = har_world()
    Z[:25] = np.nan
    c = har.fits(pr, Z, y, np.arange(len(pr)))
    p = har.predict(pr, Z, c)
    assert np.allclose(p[:25], c["AFLT"][1]) and np.isfinite(p).all()
    with pytest.raises(SystemExit):
        har.fit_ticker(Z, y, np.arange(50))


def test_har_design_is_pit_perturbed_rv_after_x_does_not_change_rows_before(W):
    X = pd.Timestamp("2018-06-01")
    P2 = W.P.assign(rv_pit=np.where(W.P["date"] > X, W.P["rv_pit"] * 1000, W.P["rv_pit"]))
    a, b = har.design(W.pr, W.P), har.design(W.pr, P2)
    old = (W.pr["date"] <= X).to_numpy()
    assert np.array_equal(a[old], b[old], equal_nan=True) and not np.array_equal(a, b, equal_nan=True)
    assert np.isnan(a[:3, 1]).any() or np.isnan(a[:25, 2]).any()  # окна l5, l22 в начале ряда неполные


# ---- обучение: вложение, init_score, по бумагам ---------------------------------------------------------------------------------
def test_pool_without_mask_equals_lgb_fit_model_bitwise(W):
    sp, A, seed = T5.gf_spec(), 2019, 42
    keep, _ = fit.fit_rows(W.pr, A, sp, np.zeros(len(W.pr), bool))
    m = fit.fit_pool(W.X15, W.y, keep, fit.params(sp, seed, A))
    m0, _, _ = gbm.lgb_fit_model(W.pr, W.X15, W.y, A, sp, seed, T5.lgb_cfg())
    te = W.pr.index[W.pr["date"].dt.year == 2019].to_numpy()
    assert np.array_equal(fit.predict(m, W.X15, te), eng._pred(m0, W.X15, te))


def test_init_score_is_added_to_prediction_and_forgetting_it_is_caught(W):
    sp, A = T5.gf_spec(), 2019
    keep, _ = fit.fit_rows(W.pr, A, sp, np.zeros(len(W.pr), bool))
    Zh = har.design(W.pr, W.P)
    H = har.init_score(W.pr, Zh, W.y, keep)
    m = fit.fit_pool(W.X15, W.y, keep, fit.params(sp, 42, A), H)
    te = W.pr.index[W.pr["date"].dt.year == 2019].to_numpy()
    good, forgot = fit.predict(m, W.X15, te, H), fit.predict(m, W.X15, te, None)
    err = lambda f: float(np.abs(np.log(f) - W.y[te]).mean())  # noqa: E731
    assert err(good) < 0.8 * err(forgot) and not np.allclose(good, forgot)
    assert not np.allclose(fit.predict(m, W.X15, te, np.zeros(len(W.pr))), good)


def test_tick_models_use_own_rows_rule_of_leaves_and_foreign_control():
    pr = pd.concat([pd.DataFrame({"ticker": t, "date": pd.bdate_range("2016-01-04", periods=120 + 10 * k)}) for k, t in enumerate(TICKERS)], ignore_index=True)
    X = np.random.default_rng(2).normal(size=(len(pr), 15))
    y = pr["ticker"].map({t: float(k) for k, t in enumerate(TICKERS)}).to_numpy()  # у бумаги своя константа
    sp = T5.gf_spec()
    p = fit.params(sp, 42, 2019)
    models = fit.fit_tick(pr, X, y, np.arange(len(pr)), p)
    assert set(models) == set(TICKERS)
    n_all, t = len(pr), "LKOH"
    n_t = int((pr["ticker"] == t).sum())
    assert models[t].get_params()["num_leaves"] == 4 and models[t].get_params()["min_child_samples"] == max(5, round(43 * n_t / n_all))
    te = np.arange(len(pr))
    own, alien = fit.predict_tick(models, pr, X, te, False), fit.predict_tick(models, pr, X, te, True)
    k = (pr["ticker"] == t).to_numpy()
    assert abs(np.log(own[k]).mean() - TICKERS.index(t)) < 1e-6
    assert abs(np.log(alien[k]).mean() - (TICKERS.index(t) + 1)) < 1e-6  # чужая бумага: модель следующего по алфавиту (независимо от `neighbor`)


def test_step_columns_and_meta_for_all_kinds_on_small_world(W):
    mask = inputs.defect_mask(W.pr, pairs_of(W.pr))
    out = {}
    for cid in ("B0", "B0X", "H5-22", "H5-23", "HAR", "H5-21.S"):
        cfg = spec.CONFIGS[cid]
        X, Zh, _ = fit.matrices(cfg, W)
        out[cid] = fit.step(cfg, W, X, Zh, mask, 2019, 42)
    assert out["B0"]["meta"]["n_excluded"] == 0 and out["B0X"]["meta"]["n_excluded"] == 23
    assert out["H5-22"]["meta"]["n_models"] == 17 and "f_foreign" in out["H5-22"]["test"].columns
    assert out["H5-21.S"]["meta"]["n_inputs"] == 19 and out["B0"]["meta"]["n_inputs"] == 15
    assert out["HAR"]["meta"]["n_models"] == 0 and out["B0"]["meta"]["n_trees"] == 175
    assert not np.allclose(out["B0"]["test"]["f"], out["B0X"]["test"]["f"])  # маска меняет обучение
    assert set(out["B0"]["test"]["date"].dt.year) == {2019, 2020}
    cfg = spec.CONFIGS["HAR"]
    te = out["HAR"]["test"]
    keep, _ = fit.fit_rows(W.pr, 2019, T5.gf_spec(), mask)
    Zh = har.design(W.pr, W.P)
    ref = {t: np.linalg.lstsq(np.column_stack([np.ones(len(r)), Zh[r]]), W.y[r], rcond=None)[0] for t in ("AFLT",) for r in [keep[(W.pr["ticker"].to_numpy()[keep] == t) & np.isfinite(Zh[keep]).all(axis=1)]]}
    k = (te["ticker"] == "AFLT") & (te["date"] == te["date"].iloc[300])
    row = W.pr.index[(W.pr["ticker"] == "AFLT") & (W.pr["date"] == te["date"].iloc[300])][0]
    assert cfg.kind == "har" and np.isclose(np.log(te.loc[k, "f"].iloc[0]), ref["AFLT"][0] + Zh[row] @ ref["AFLT"][1:])


# ---- ансамбль, Холм, порядок, граница dev ------------------------------------------------------------------------------------
def frame(f):
    d = pd.bdate_range("2019-01-01", periods=len(f))
    return pd.DataFrame({"date": d, "ticker": "AFLT", "rv": 1.0, "tp": d, "f": np.asarray(f, float)})


def test_ensemble_is_geometric_mean_with_equal_weights():
    e = rows.ens_raw([frame([1.0, 4.0, 9.0])], [frame([4.0, 4.0, 1.0])])[0]
    assert np.allclose(e["f"], [2.0, 4.0, 3.0]) and not np.allclose(e["f"], [2.5, 4.0, 5.0])  # не арифметическое
    assert np.allclose(rows.ens_raw([frame([2.0, 3.0])], [frame([2.0, 3.0])])[0]["f"], [2.0, 3.0])
    with pytest.raises(ValueError):
        rows.ens_raw([frame([1.0, 2.0])], [frame([1.0, 2.0, 3.0])])


def test_holm_known_values_and_nan_is_one():
    h = rows.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": float("nan")})
    assert np.isclose(h["a"], 0.04) and np.isclose(h["c"], 0.09) and np.isclose(h["b"], 0.09) and h["d"] == 1.0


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
    (doc / "H5-20.md").write_text("изменена")
    (out / "B0.h5.s42.a2017.abc.json").write_text("{}")  # файл обучения старше регистрации (2099)
    bad = checks.order_problems(doc, out)
    assert any("H5-20.md" in b for b in bad) and any("раньше регистрации" in b for b in bad)


def test_guard_refuses_features_table_after_dev_and_spec_counts():
    ok, late = pd.DataFrame({"date": [pd.Timestamp("2021-12-30")]}), pd.DataFrame({"date": [pd.Timestamp("2022-01-03")]})
    assert checks.guard_problems(ok) == [] and checks.guard_problems(late) != []
    assert spec.N_MODELS == 225 and set(spec.CONTROL.values()) - set(spec.CONFIGS) == {"H5-22.F"}
    assert len(market.__dict__) > 0 and spec.DEFECT.name == "PARY.csv" and spec.CUT == pd.Timestamp("2021-12-31")
