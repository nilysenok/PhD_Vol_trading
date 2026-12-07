"""Тесты листа В26-TIK (`models_v2/gl3v/lgbm_nhtik`): опора по тикерам (выравнивание, PIT, мутанты), шаг по бумагам (init_score, правило «без опоры»), одноразовая команда --full чистой S0 (на синтетике)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_nhtik import opora, s0full, shag
from models_v2.gl3v.lgbm_nhtik.__main__ import main as cli_main

TK = ["AAA", "BBB"]


def _pairs(n: int = 150) -> pd.DataFrame:
    rows = []
    for t in TK:
        d = pd.bdate_range("2017-01-02", periods=n)
        rows.append(pd.DataFrame({"ticker": t, "date": d, "tp": d + pd.Timedelta(days=1), "y": np.linspace(-6, -4, n) + (0.1 if t == "BBB" else 0.0)}))
    return pd.concat(rows, ignore_index=True)


def _opora(pr: pd.DataFrame, **over) -> pd.DataFrame:
    o = pd.DataFrame({"ticker": pr["ticker"], "date": pr["date"], "tp": pr["tp"], "rv": pr["y"], "f": np.exp(pr["y"] - 0.2),
                      "t_max": pr["date"] - pd.Timedelta(days=30), "tp_max": pr["date"] - pd.Timedelta(days=29)})
    for k, v in over.items():
        o[k] = v
    return o


def test_align_known_answer_is_ln_f():
    pr = _pairs()
    o = _opora(pr)
    H = opora.align(pr, o)
    assert np.allclose(H, np.log(o["f"]))


def test_mutant_in_sample_opora_is_refused():
    pr = _pairs()
    o = _opora(pr, t_max=pr["date"], tp_max=pr["date"] - pd.Timedelta(days=1))  # оценка видела день прогноза
    with pytest.raises(opora.OporaError):
        opora.align(pr, o)
    o2 = _opora(pr, tp_max=pr["date"] + pd.Timedelta(days=5))  # цель в выборке оценки позже даты
    assert opora.pit_ok(o2) == len(o2)
    with pytest.raises(opora.OporaError):
        opora.align(pr, o2)


def test_mutant_opora_shifted_by_one_row_is_refused():
    pr = _pairs()
    o = _opora(pr)
    o["f"] = o.groupby("ticker")["f"].shift(1).bfill()  # прогноз сдвинут — rv остаётся прежним, но если сдвинуты и ключи (rv), ловится по rv
    o["rv"] = o.groupby("ticker")["rv"].shift(1).bfill()
    with pytest.raises(opora.OporaError):
        opora.align(pr, o)


def test_mutant_wrong_target_date_is_refused():
    pr = _pairs()
    o = _opora(pr, tp=pr["tp"] + pd.Timedelta(days=1))
    with pytest.raises(opora.OporaError):
        opora.align(pr, o)


def test_missing_opora_rows_are_nan_and_excluded_from_fit():
    pr = _pairs()
    o = _opora(pr).iloc[10:].reset_index(drop=True)  # первые 10 строк каждой — без опоры (как строки до 10.2015)
    o = o[~((o["ticker"] == "AAA") & (o["date"] < pr["date"].iloc[10]))]
    H = opora.align(pr, o)
    miss = np.flatnonzero(~np.isfinite(H))
    assert len(miss) > 0
    kept = opora.has(H, np.arange(len(pr)))
    assert not set(kept) & set(miss) and len(kept) == len(pr) - len(miss)


def _run(pr, H, fit, es, test, mc=5):
    y = pr["y"].to_numpy(float)
    X = np.random.default_rng(0).normal(size=(len(pr), 3))
    mk = lambda n, N: {"n_estimators": 30, "num_leaves": 4, "min_child_samples": mc, "learning_rate": 0.1, "verbose": -1, "n_jobs": 1, "metric": "l2", "random_state": 1}  # noqa: E731
    return shag.ticker_run(pr, X, y, H, fit, es, test, mk, 5)


def _split(pr):
    idx = np.arange(len(pr))
    d = pr["date"]
    return idx[(d < d.iloc[90]).to_numpy()], idx[((d >= d.iloc[90]) & (d < d.iloc[110])).to_numpy()], idx[(d >= d.iloc[110]).to_numpy()]


def test_zero_init_equals_no_init_known_answer():
    pr = _pairs()
    fit, es, test = _split(pr)
    a, _ = _run(pr, None, fit, es, test)
    b, _ = _run(pr, np.zeros(len(pr)), fit, es, test)
    assert np.allclose(a["f"], b["f"], rtol=0, atol=1e-12)


def test_forecast_is_opora_plus_trees_and_exact_residual_gives_opora():
    pr = _pairs()
    fit, es, test = _split(pr)
    H = pr["y"].to_numpy(float) - 0.3  # опора с постоянным смещением 0,3: остаток — константа
    te, meta = _run(pr, H, fit, es, test)
    f_true = np.exp(pr.loc[test, "y"].to_numpy())
    err = np.abs(np.log(te.sort_values(["ticker", "date"])["f"].to_numpy()) - np.log(pd.Series(f_true, index=pr.loc[test].index).loc[pr.loc[test].sort_values(["ticker", "date"]).index].to_numpy()))
    assert err.max() < 0.05  # деревья доучили остаток 0,3
    assert meta["n_models"] == 2


def test_rows_without_opora_never_enter_training():
    pr = _pairs()
    fit, es, test = _split(pr)
    H = pr["y"].to_numpy(float) - 0.3
    H[fit[:15]] = np.nan  # мутант проверяется счётом: n_fit обязан быть меньше
    _, meta = _run(pr, H, fit, es, test)
    full = sum(m["n_fit"] for m in _run(pr, pr["y"].to_numpy(float) - 0.3, fit, es, test)[1]["models"])
    assert sum(m["n_fit"] for m in meta["models"]) == full - 15


def test_test_row_without_opora_is_refused():
    pr = _pairs()
    fit, es, test = _split(pr)
    H = pr["y"].to_numpy(float) - 0.3
    H[test[0]] = np.nan
    with pytest.raises(SystemExit):
        _run(pr, H, fit, es, test)


def test_too_few_rows_with_opora_gives_pure_opora_without_trees():
    pr = _pairs()
    fit, es, test = _split(pr)
    H = pr["y"].to_numpy(float) - 0.3
    tk = pr["ticker"].to_numpy()
    H[fit[tk[fit] == "AAA"][3:]] = np.nan  # у AAA осталось 3 строки обучения < 2·min_child
    te, meta = _run(pr, H, fit, es, test)
    a = [m for m in meta["models"] if m["ticker"] == "AAA"][0]
    assert a["n_trees"] == 0
    rows = te[te["ticker"] == "AAA"].sort_values("date")
    assert np.allclose(np.log(rows["f"].to_numpy()), H[test[tk[test] == "AAA"]])


def test_limit_opora_read_drops_rows_after_cut(tmp_path):
    pr = _pairs(40)
    pr.loc[pr.index[-1], "date"] = pd.Timestamp("2022-03-01")
    o = _opora(pr)
    p = tmp_path / "o.parquet"
    o.to_parquet(p)
    d = opora.read(22, p)
    assert d["date"].max() <= opora.CUT and len(d) == len(o) - 1


def test_limit_cli_refuses_full_gate_and_unknown():
    assert cli_main(["--full", "--data-root", "x"]) == 2
    assert cli_main(["--gate", "--data-root", "x"]) == 2
    assert cli_main(["--bogus"]) == 2
    assert s0full.main(["--gate"]) == 2
    assert s0full.main(["--full"]) == 2


# --- одноразовая команда --full чистой S0 h22 (синтетика) ---

def _vorota(path, sha, status="разрешено"):
    path.write_text(f"candidate,status,code_sha256,date,note\n{s0full.CAND},{status},{sha},2026-12-07,тест\n")


def _synthetic_step(mat, Y, seed, threads=3):
    tk = [f"T{i:02d}" for i in range(17)]
    d = pd.bdate_range(f"{Y}-02-01", periods=10)
    df = pd.DataFrame([(x, t) for t in tk for x in d], columns=["date", "ticker"])
    return df.assign(tp=df["date"] + pd.Timedelta(days=1), rv=0.0004, f=0.0004 * (1 + 0.1 * (seed - 42)), seed=seed)


def test_full_refused_without_permission_row_reads_nothing(tmp_path):
    called = []
    p = s0full.Paths(tmp_path / "V.csv", tmp_path / "out", tmp_path / "doc")
    p.vorota.write_text("candidate,status,code_sha256,date,note\n")
    rc = s0full.main(["--full", "--data-root", "R"], p, reader=lambda r: called.append(r), stepper=_synthetic_step, dev_ready=lambda: True)
    assert rc == 3 and not called and not p.lock.exists() and not p.res_csv.exists()


def test_full_refused_on_wrong_sha_or_status_or_missing_dev(tmp_path):
    p = s0full.Paths(tmp_path / "V.csv", tmp_path / "out", tmp_path / "doc")
    sha = s0full.code_sha()
    for sh, st, dev in (("0" * 64, "разрешено", True), (sha, "ждёт", True), (sha, "разрешено", False)):
        _vorota(p.vorota, sh, st)
        called = []
        assert s0full.main(["--full", "--data-root", "R"], p, reader=lambda r: called.append(r), stepper=_synthetic_step, dev_ready=lambda dev=dev: dev) == 3
        assert not called and not p.lock.exists()


def test_full_runs_once_locks_and_refuses_repeat(tmp_path):
    p = s0full.Paths(tmp_path / "V.csv", tmp_path / "out", tmp_path / "doc")
    _vorota(p.vorota, s0full.code_sha())
    assert s0full.main(["--full", "--data-root", "R"], p, reader=lambda r: None, stepper=_synthetic_step, dev_ready=lambda: True) == 0
    assert p.lock.exists() and p.series.exists() and p.res_csv.exists() and p.res_md.exists()
    res = pd.read_csv(p.res_csv).iloc[0]
    assert abs(res["М17 full A"] - res["М17 full B"]) < 1e-12 or res["М17 full B"] > 0  # синтетика: оба определены
    called = []
    assert s0full.main(["--full", "--data-root", "R"], p, reader=lambda r: called.append(r), stepper=_synthetic_step, dev_ready=lambda: True) == 3
    assert not called


def test_full_reader_at_dev_limit_equals_dev_matrix():
    """Известный ответ читателя --full: с пределом 31.12.2021 он даёт ту же матрицу S0-1 h22, что dev-путь `lgbm_s0.fit` (читаются только строки dev)."""
    from pathlib import Path
    root = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
    if not (root / "data/regen/features_pit_v3.parquet").exists():
        pytest.skip("нет входов dev")
    from models_v2.gl3v.lgbm_s0 import fit as F
    a, b = s0full.read_full(root, pd.Timestamp("2021-12-31")), F.build_matrix(root, "S0-1", 22)
    assert a[3] == b[3] and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert (a[0][["date", "ticker", "tp"]].to_numpy() == b[0][["date", "ticker", "tp"]].to_numpy()).all()


def test_s0score_known_reads_saved_series_from_load_tuple(monkeypatch):
    """`F.load` отдаёт ({зерно: кадр}, мета); `known` обязана взять кадр, а не индексировать кортеж (падало: IndexError)."""
    from models_v2.gl3v.lgbm_nhtik import s0, s0score
    from models_v2.gl3v.lgbm_s0 import fit as F
    df = pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=3), "ticker": "AAA", "f": [0.01, 0.02, 0.03]})
    monkeypatch.setattr(F, "build_matrix", lambda *a, **k: None)
    monkeypatch.setattr(F, "load", lambda *a, **k: ({42: df.copy()}, [{}]))
    monkeypatch.setattr(s0, "step", lambda *a, **k: {"test": df.copy()})
    d, bit = s0score.known("R")
    assert d == 0.0 and bit is True


def test_s0_h1_anchor_steps_have_no_duplicate_keys(tmp_path, monkeypatch):
    """h1: шаги 2018/2020 перекрывают тест якорных (Y, Y+1); оценка берёт только 2017/2019/2021 (падало: дубли ключей в s0.load)."""
    from models_v2.gl3v.lgbm_nhtik import s0, s0score
    from models_v2.gl3v.lgbm_s0 import fit as F
    monkeypatch.setattr(F, "columns", lambda *a, **k: (None, ["x"]))
    monkeypatch.setattr(F, "data_sha", lambda *a, **k: "d")
    for Y in F.YEARS:
        yrs = [y for y in (Y, Y + 1) if y <= 2021]
        d = pd.DataFrame({"date": [pd.Timestamp(f"{y}-03-01") for y in yrs], "ticker": "AAA", "rv": 1.0, "f": float(Y)})
        d.to_parquet(s0.path_of(1, 42, Y, s0.key_of(1, 42, Y, False, ["x"], "d"), "parquet", tmp_path))
    r = s0score.anchors("R", 1, seeds=(42,), out=tmp_path)[42]
    assert not r.duplicated(["date", "ticker"]).any() and sorted(set(r["f"])) == [2017.0, 2019.0, 2021.0] and len(r) == 5


def test_full_lock_survives_failure_after_lock(tmp_path):
    p = s0full.Paths(tmp_path / "V.csv", tmp_path / "out", tmp_path / "doc")
    _vorota(p.vorota, s0full.code_sha())

    def boom(r):
        raise RuntimeError("сбой чтения")
    with pytest.raises(RuntimeError):
        s0full.main(["--full", "--data-root", "R"], p, reader=boom, stepper=_synthetic_step, dev_ready=lambda: True)
    assert p.lock.exists() and not p.res_csv.exists()  # замок оставлен: повтор — только по решению дирижёра
    assert s0full.main(["--full", "--data-root", "R"], p, reader=lambda r: None, stepper=_synthetic_step, dev_ready=lambda: True) == 3
