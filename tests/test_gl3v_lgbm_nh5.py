"""В26-H5: h5 на новой опоре (виды P, O, PO). Синтетика с известным ответом и подложенные ошибки; сеть и настоящие данные не читаются."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_h5a import layer
from models_v2.gl3v.lgbm_nh5 import fit, opora, run, spec, table, vorota
from models_v2.gl3v.lgbm_nht import chain

SP = {"boost": "gbdt", "hp": {"min_split_gain": 0.0, "min_child_samples": 20, "num_leaves": 8, "max_depth": 4}, "hp_by_year": {}, "metric": "l2", "ntrees": None, "split": "P", "esy": 2,
      "refit": None, "perm": None, "feat": "pit_med"}
LAM = 0.625
N_TEST_TREES = 12


@pytest.fixture(autouse=True)
def short_ensembles(monkeypatch):
    """Число деревьев в тестах — 12 вместо 175 (скорость); логика обучения та же."""
    monkeypatch.setattr(fit, "CFG", fit.gbm.LCfg(N_TEST_TREES, "fit", spec.REFIT, spec.GROUP, spec.SEEDS))


def world(seed: int = 0):
    """Панель 17 бумаг 2014-06…2020-02 (h = 5), пары, 15 входов, опора по правилам файла (годовой якорь, ранний с 01.10.2015, до — нет)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2014-06-02", "2020-02-14")
    parts = []
    for t in TICKERS:
        lv = np.zeros(len(days))
        for i in range(1, len(days)):
            lv[i] = 0.9 * lv[i - 1] + 0.3 * rng.standard_normal()
        d = pd.DataFrame({"date": days, "ticker": t, "rv": np.exp(lv - 8.0)})
        d["tp"], d["y"] = d["date"].shift(-5), d["rv"].shift(-5)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True)
    pr = P.dropna(subset=["tp"]).reset_index(drop=True)
    Xs = np.column_stack([np.log(pr["rv"])] + [rng.standard_normal(len(pr)) for _ in range(14)])
    return P, pr, Xs, np.log(pr["y"].to_numpy() + 1e-10), make_opora(pr, rng)


def make_opora(pr: pd.DataFrame, rng) -> pd.DataFrame:
    op = pr[["ticker", "date", "tp"]].assign(rv=pr["y"].to_numpy())
    yr = op["date"].dt.year
    early = (op["date"] >= "2015-10-01") & (op["date"] < "2016-01-01")
    op["anchor"] = np.where(early, pd.Timestamp("2015-10-01"), pd.to_datetime(yr.astype(str) + "-01-01"))
    op["anchor"] = pd.to_datetime(op["anchor"])
    has = op["date"] >= "2015-10-01"
    b = pd.Series(rng.uniform(0.2, 0.5, len(op)), index=op.index).groupby([op["ticker"], op["anchor"]]).transform("first")
    op["v_den"] = b * pr["rv"].to_numpy() ** LAM
    op["v_nedelya"] = 0.3 * pr["rv"].rolling(5, min_periods=1).mean().to_numpy() ** LAM
    op["v_mesyac"], op["v_skachok"], op["v_const"] = 0.1 * pr["rv"].to_numpy() ** LAM, 0.01 * rng.random(len(op)), 0.001
    op["zraw"] = op[["v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const"]].sum(axis=1)
    op["z"] = op["zraw"]
    op["f"] = op["z"] ** (1.0 / LAM)
    op["repl"], op["rannij"] = False, early.astype(int)
    op["t_max"], op["tp_max"] = op["date"] - pd.Timedelta(days=40), op["date"] - pd.Timedelta(days=30)
    for c in ("f", "z", "zraw", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const", "t_max", "tp_max", "anchor"):
        op.loc[~has, c] = pd.NaT if c in ("t_max", "tp_max", "anchor") else np.nan
    return op[opora.COLS]


@pytest.fixture(scope="module")
def W():
    return world()


def attached(W):
    _, pr, _, _, op = W
    return opora.attach(pr, op)


# ---- опора: согласованность строки, ключи, PIT, сдвиг -------------------------------------------------------------------------------------------------------
def test_identity_ok_and_shifted_f_caught(W):
    op = W[4]
    opora.check_identity(op)
    bad = op.copy()
    bad["f"] = bad.groupby("ticker")["f"].shift(-1)  # прогноз взят на строку вперёд
    with pytest.raises(opora.OporaError):
        opora.check_identity(bad)


def test_align_ok_and_key_shift_caught(W):
    _, pr, _, _, op = W
    m = opora.attach(pr, op)
    assert len(m) == len(pr) and m["f"].notna().sum() < len(m) and m["f"].notna().any()
    bad = op.copy()
    bad["date"] = bad.groupby("ticker")["date"].shift(1)  # запись t+1 приписана строке t
    with pytest.raises(opora.OporaError):
        opora.attach(pr, bad.dropna(subset=["date"]))


def test_mutant_opora_shifted_one_row_forward_is_caught(W):
    """Все значения опоры (f, z, части) взяты со строки t+1, ключи свои: тождество цело, но вклад дня ≠ коэффициент × RV_t^λ внутри якоря."""
    _, pr, _, _, op = W
    bad = op.copy()
    cols = ["f", "z", "zraw", "v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const", "t_max", "tp_max", "anchor"]
    bad[cols] = bad.groupby("ticker")[cols].shift(-1)
    opora.check_identity(bad)
    with pytest.raises(opora.OporaError, match="сдвиг"):
        opora.attach(pr, bad)


def test_pit_ok_and_mutant_insample_opora_is_caught(W):
    """Внутривыборочная опора: оценка видела цель строки (tp_max ≥ даты) — attach и охрана обучения отказывают."""
    _, pr, _, _, op = W
    opora.check_pit(op)
    bad = op.copy()
    bad["tp_max"] = bad["tp"]  # оценка включала пару строки
    with pytest.raises(opora.OporaError, match="PIT"):
        opora.check_pit(bad)
    m = attached(W)
    m_bad = m.assign(tp_max=m["tp"], t_max=m["date"])
    D = fit.Design(W[2], W[3], m_bad, "O")
    A = 2019
    fit_rows = np.flatnonzero((pr["tp"] <= pd.Timestamp(A - 3, 12, 31)).to_numpy() & D.ok)
    with pytest.raises(fit.TrainError, match="внутривыборочная"):
        fit.check_train(pr, fit_rows, D, A)


# ---- виды ---------------------------------------------------------------------------------------------------------------------------------------------------
def test_view_p_keeps_rows_without_opora_as_nan(W):
    _, pr, Xs, y, _ = W
    m = attached(W)
    D = fit.Design(Xs, y, m, "P")
    assert D.X.shape[1] == 15 + len(spec.P_COLS) and (D.y == y).all() and (D.off == 0).all()
    no = ~D.ok
    assert no.any() and np.isnan(D.X[no][:, 15:]).all() and np.isfinite(D.X[D.ok][:, 15:]).all()
    fit_all = np.arange(len(pr))
    assert len(fit.train_rows(fit_all, D.ok, "P")) == len(pr)  # строки без опоры остаются


def test_view_o_residual_target_and_rows_without_opora_out_of_training(W):
    _, pr, Xs, y, _ = W
    m = attached(W)
    D = fit.Design(Xs, y, m, "O")
    assert D.X.shape[1] == 15
    assert np.allclose(D.y[D.ok] + D.off[D.ok], y[D.ok]) and np.allclose(D.off[D.ok], np.log(m.loc[D.ok, "f"]))
    rows = fit.train_rows(np.arange(len(pr)), D.ok, "O")
    assert D.ok[rows].all() and len(rows) == int(D.ok.sum()) < len(pr)


def test_no_opora_row_in_view_o_training_mutant_is_caught(W, monkeypatch):
    _, pr, Xs, y, _ = W
    D = fit.Design(Xs, y, attached(W), "O")
    monkeypatch.setattr(fit, "train_rows", lambda fit_idx, ok, view: fit_idx)  # мутант: фильтр по опоре убран
    fit_idx = np.arange(len(pr))
    assert (~D.ok[fit_idx]).any()
    with pytest.raises(fit.TrainError, match="без опоры"):
        fit.fit_on(pr, D, fit_idx[pr["tp"] <= pd.Timestamp(2018, 12, 31)], 2019, SP, 42)


def test_view_o_prediction_refuses_row_without_opora(W):
    _, pr, Xs, y, _ = W
    D = fit.Design(Xs, y, attached(W), "O")
    mod, _ = fit.fit_on(pr, D, np.flatnonzero((pr["tp"] <= pd.Timestamp(2018, 12, 31)).to_numpy()), 2019, SP, 42)
    with pytest.raises(fit.TrainError, match="без опоры"):
        fit.predict(mod, D, np.flatnonzero(~D.ok)[:5])


def test_known_answer_view_n_equals_plain_engine_fit_bitwise(W):
    """Вид N (без опоры) = прямое обучение движка на тех же строках: прогноз равен побитно (гейт G2 на синтетике)."""
    _, pr, Xs, y, _ = W
    D = fit.Design(Xs, y, attached(W), "N")
    idx = np.flatnonzero((pr["tp"] <= pd.Timestamp(2018, 12, 31)).to_numpy())
    mod, n = fit.fit_on(pr, D, idx, 2019, SP, 43)
    ref = lgb.LGBMRegressor(**fit.gbm.lgb_params(SP, 43, 2019, N_TEST_TREES, fit.CFG)).fit(Xs[idx], y[idx])
    te = np.flatnonzero((pr["date"].dt.year == 2019).to_numpy())
    want = np.clip(np.exp(ref.predict(Xs[te])), 1e-10, None)
    assert n == len(idx) and (fit.predict(mod, D, te) == want).all()


def test_mutant_wrong_train_boundary_is_caught(W):
    _, pr, Xs, y, _ = W
    D = fit.Design(Xs, y, attached(W), "P")
    late = np.flatnonzero((pr["tp"] <= pd.Timestamp(2019, 6, 30)).to_numpy())
    with pytest.raises(fit.TrainError):
        fit.check_train(pr, late, D, 2019)


# ---- таблица ------------------------------------------------------------------------------------------------------------------------------------------------
def test_table_render_width_and_sign():
    base = {"vid": "действующая", "m17_dev": 0.361472, "pct_vs_ref": 0.0, "better_of_17": 0, "read_A": 0.361472, **{f"y{y}": 0.3 for y in spec.DEV_YEARS}, "y2019_ref": 0.386,
            **{f"s{s}": 0.36 for s in spec.SEEDS}}
    worse = {**base, "vid": "PO", "m17_dev": 0.38, "pct_vs_ref": 100 * (0.361472 - 0.38) / 0.361472, "better_of_17": 3}
    md = table.render([base, worse])
    assert max(len(line) for line in md.splitlines()) <= 60
    assert "-5,13" in md and "0,361472" in md and "| PO |" in md


# ---- ворота: --full и --t19 на синтетике ----------------------------------------------------------------------------------------------------------------------
def _paths(tmp_path, sha=None, status="разрешено", cand=None):
    P = vorota.Paths(vorota_csv=tmp_path / "VOROTA.csv", out=tmp_path / "out")
    if cand:
        (tmp_path / "VOROTA.csv").write_text(f"candidate,status,code_sha256,date,note\n{cand},{status},{sha or vorota.code_sha()},2026-12-07,тест\n", encoding="utf-8")
    return P


def _world(W) -> run.World:
    P, pr, Xs, y, _ = W
    return run.World(SP, pr, Xs, y, attached(W), P[["date", "ticker", "rv", "tp", "y"]], layer.anchor_m252(P), [])


def test_full_refuses_without_vorota_row_and_reads_nothing(tmp_path):
    called = []
    rc = vorota.cli(["--full", "--vid", "P", "--data-root", "x"], _paths(tmp_path), {"full": lambda e, lg: called.append(1)})
    assert rc == 3 and not called and not (tmp_path / "out").exists()


def test_full_refuses_wrong_sha_and_wrong_status(tmp_path):
    for kw in ({"sha": "0" * 64}, {"status": "запрещено"}):
        P = _paths(tmp_path, cand=vorota.candidate("O", "full"), **kw)
        assert vorota.cli(["--full", "--vid", "O", "--data-root", "x"], P, {"full": lambda e, lg: 1 / 0}) == 3


def test_cli_usage_and_unknown_view(tmp_path):
    assert vorota.cli(["--full", "--vid", "N", "--data-root", "x"], _paths(tmp_path)) == 2
    assert vorota.cli(["--full", "--vid", "P"], _paths(tmp_path)) == 2
    assert vorota.cli(["--zzz"], _paths(tmp_path)) == 2


def test_full_runs_once_on_synthetic_dev_part_equal_and_lock_blocks_repeat(tmp_path, W, monkeypatch):
    monkeypatch.setattr(spec, "FULL_YEARS", (2017, 2018, 2019))
    P = _paths(tmp_path, cand=vorota.candidate("PO", "full"))
    Wd = _world(W)
    P.out.mkdir()
    S, _, _ = run.run_view(Wd, "PO", (2017, 2018), pd.Timestamp("2030-01-01"))
    S.to_parquet(P.dev("PO"), index=False)
    rc = vorota.cli(["--full", "--vid", "PO", "--data-root", "x"], P, {"full": lambda e, lg: Wd})
    res = json.loads(P.result("PO", "full").read_text(encoding="utf-8"))
    assert rc == 0 and res["dev_part_max_dlnG"] <= spec.DEV_TOL and res["rows"] > len(S) and P.lock("PO", "full").exists() and 0 < res["m17_full_A"] < 5
    assert vorota.cli(["--full", "--vid", "PO", "--data-root", "x"], P, {"full": lambda e, lg: 1 / 0}) == 3  # повтор отказывает до чтения


def test_full_failure_after_lock_leaves_lock_and_blocks_repeat(tmp_path):
    P = _paths(tmp_path, cand=vorota.candidate("P", "full"))
    P.out.mkdir()
    pd.DataFrame({"date": []}).to_parquet(P.dev("P"))
    with pytest.raises(ZeroDivisionError):
        vorota.cli(["--full", "--vid", "P", "--data-root", "x"], P, {"full": lambda e, lg: 1 / 0})
    assert P.lock("P", "full").exists() and vorota.cli(["--full", "--vid", "P", "--data-root", "x"], P, {"full": lambda e, lg: 1 / 0}) == 3


def test_full_dev_part_mismatch_refuses_and_keeps_lock(tmp_path, W, monkeypatch):
    monkeypatch.setattr(spec, "FULL_YEARS", (2017, 2018))
    P = _paths(tmp_path, cand=vorota.candidate("P", "full"))
    Wd = _world(W)
    P.out.mkdir()
    S, _, _ = run.run_view(Wd, "P", (2017, 2018), pd.Timestamp("2030-01-01"))
    S["G_s42"] = S["G_s42"] * 1.001  # подмена dev-ряда
    S.to_parquet(P.dev("P"), index=False)
    with pytest.raises(vorota.Refusal, match="не равна dev-ряду"):
        vorota.cli(["--full", "--vid", "P", "--data-root", "x"], P, {"full": lambda e, lg: Wd})
    assert P.lock("P", "full").exists() and not P.result("P", "full").exists()


def test_t19_trains_only_to_2017_and_opens_once(tmp_path, W):
    Pn, pr, Xs, y, _ = W
    P = _paths(tmp_path, cand=vorota.candidate("O", "t19"))
    A = chain.anchors_of(Pn[["date", "ticker", "rv"]])
    ld = {"t19": lambda e, lg: (SP, pr, Xs, y, attached(W), A)}
    assert vorota.cli(["--t19", "--vid", "O", "--data-root", "x"], P, ld) == 0
    res = json.loads(P.result("O", "t19").read_text(encoding="utf-8"))
    assert res["rows"] == int((pr["date"].dt.year == 2019).sum()) and 0 < res["m17_t19_G"] < 5
    assert all(n < len(pr) for _, n in res["kl1_c_and_n_fit"].values())
    assert len((P.out / "OPENINGS_NH5.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert vorota.cli(["--t19", "--vid", "O", "--data-root", "x"], P, ld) == 3


def test_t19_mutant_train_end_2018_is_caught(tmp_path, W, monkeypatch):
    Pn, pr, Xs, y, _ = W
    P = _paths(tmp_path, cand=vorota.candidate("P", "t19"))
    monkeypatch.setattr(vorota, "TRAIN_END", pd.Timestamp("2018-12-31"))
    A = chain.anchors_of(Pn[["date", "ticker", "rv"]])
    with pytest.raises(Exception, match="позже"):
        vorota.cli(["--t19", "--vid", "P", "--data-root", "x"], P, {"t19": lambda e, lg: (SP, pr, Xs, y, attached(W), A)})
