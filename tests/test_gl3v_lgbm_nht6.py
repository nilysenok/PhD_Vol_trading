"""В31-T19R: h5 теста 2019, чтение (а). Синтетика с известным ответом и подложенные ошибки; сеть и настоящие данные не читаются."""
from __future__ import annotations

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common.data import TICKERS
from models_v2.gl3v.lgbm_h5a import layer
from models_v2.gl3v.lgbm_nh5 import fit, opora
from models_v2.gl3v.lgbm_nht import chain
from models_v2.gl3v.lgbm_nht6 import __main__ as cli
from models_v2.gl3v.lgbm_nht6 import data, frozen, gate, known, pipeline, run, spec

SP = {"boost": "gbdt", "hp": {"min_split_gain": 0.0, "min_child_samples": 20, "num_leaves": 8, "max_depth": 4}, "hp_by_year": {}, "metric": "l2", "ntrees": None, "split": "P", "esy": 2,
      "refit": None, "perm": None, "feat": "pit_med"}
LAM = 0.625
FZ = {42: (1.30, 0.375), 43: (1.31, 0.375), 44: (1.32, 0.375)}
T = pd.Timestamp


@pytest.fixture(autouse=True)
def short_ensembles(monkeypatch):
    monkeypatch.setattr(fit, "CFG", fit.gbm.LCfg(12, "fit", 2, "F15", spec.SEEDS))
    monkeypatch.setattr(spec, "N_TEST", None)


def make_opora(pr: pd.DataFrame, rng, scale: float) -> pd.DataFrame:
    op = pr[["ticker", "date", "tp"]].assign(rv=pr["y"].to_numpy())
    yr = op["date"].dt.year
    op["anchor"] = pd.to_datetime(yr.astype(str) + "-01-01")
    b = pd.Series(rng.uniform(0.2, 0.5, len(op)), index=op.index).groupby([op["ticker"], op["anchor"]]).transform("first") * scale
    op["v_den"] = b * pr["rv"].to_numpy() ** LAM
    op["v_nedelya"] = 0.3 * pr["rv"].rolling(5, min_periods=1).mean().to_numpy() ** LAM
    op["v_mesyac"], op["v_skachok"], op["v_const"] = 0.1 * pr["rv"].to_numpy() ** LAM, 0.01 * rng.random(len(op)), 0.001
    op["zraw"] = op[["v_den", "v_nedelya", "v_mesyac", "v_skachok", "v_const"]].sum(axis=1)
    op["z"] = op["zraw"]
    op["f"] = op["z"] ** (1.0 / LAM)
    op["repl"], op["rannij"] = False, 0
    op["t_max"], op["tp_max"] = op["date"] - pd.Timedelta(days=40), op["date"] - pd.Timedelta(days=30)
    return op[opora.COLS]


def world(seed: int = 0):
    """Панель 17 бумаг 2016-01…2020-02 (h = 5): prep загрузчика (spec, пары со столбцами y, y5, ln y, якоря m252), файлы опоры общий и прогона."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2016-01-04", "2020-02-14")
    parts = []
    for t in TICKERS:
        lv = np.zeros(len(days))
        for i in range(1, len(days)):
            lv[i] = 0.9 * lv[i - 1] + 0.3 * rng.standard_normal()
        d = pd.DataFrame({"date": days, "ticker": t, "rv": np.exp(lv - 8.0)})
        d["tp"], d["y"] = d["date"].shift(-5), d["rv"].shift(-5)
        parts.append(d)
    P = pd.concat(parts, ignore_index=True)
    P = P[P["date"] <= "2019-12-30"].reset_index(drop=True)
    pr = P.dropna(subset=["tp"]).reset_index(drop=True)
    pr["y5"] = pr["y"]
    Xs = np.column_stack([np.log(pr["rv"])] + [rng.standard_normal(len(pr)) for _ in range(14)])
    common = make_opora(pr, np.random.default_rng(1), 1.0)
    runf = make_opora(pr, np.random.default_rng(2), 1.7)
    runf = runf[runf["date"] >= "2018-01-01"].reset_index(drop=True)
    prep = (SP, pr, Xs, np.log(pr["y"].to_numpy() + 1e-10), chain.anchors_of(P[["date", "ticker", "rv"]]))
    return prep, common, runf


@pytest.fixture(scope="module")
def W(tmp_path_factory):
    prep, common, runf = world()
    d = tmp_path_factory.mktemp("w")
    common.to_parquet(d / "common.parquet", index=False)
    runf.to_parquet(d / "run.parquet", index=False)
    (d / "T19_P.json").write_text(json.dumps({"kl1_c_and_n_fit": {str(s): [c, 1] for s, (c, _) in FZ.items()}}), encoding="utf-8")
    pd.DataFrame({"seed": np.repeat(list(spec.SEEDS), 5), "w": 0.375, "rv": 9.0}).to_parquet(d / "T19_P.parquet", index=False)
    return {"prep": prep, "common": common, "run": runf, "dir": d, "files": {"common_path": d / "common.parquet", "run_path": d / "run.parquet", "frozen_json": d / "T19_P.json", "frozen_pq": d / "T19_P.parquet"}}


def asm(W, border, reveal=False, **kw):
    return data.assemble(W["prep"], border, reveal, [], W["files"]["common_path"], W["files"]["run_path"], **kw)


# ---- обучение: ни одна пара с целью позже 31.12.2018 ---------------------------------------------------------------------------------------------------------
def test_train_pairs_end_2018_and_more_rows_than_2017(W):
    D = asm(W, spec.TRAIN_END)
    i18, i17 = run.train_idx(D.pr, spec.TRAIN_END), run.train_idx(D.pr, spec.KNOWN_END)
    assert D.pr.loc[i18, "tp"].max() <= T("2018-12-31") and (D.pr["tp"] > "2018-12-31").sum() > 0
    assert set(i17) < set(i18) and len(i18) > len(i17) > 1000
    assert D.pr.loc[np.setdiff1d(i18, i17), "tp"].between("2018-01-01", "2018-12-31").all()  # добавлены только пары с целью в 2018 году
    design = fit.Design(D.Xs, D.ylog, D.m, "P")
    m, n = run.fit_border(D, design, 42, spec.TRAIN_END)
    assert n == len(i18) and m.booster_.num_trees() == 12


def test_mutant_target_in_2019_is_caught(W, monkeypatch):
    D = asm(W, spec.TRAIN_END)
    design = fit.Design(D.Xs, D.ylog, D.m, "P")
    with pytest.raises(run.GuardError):
        run.fit_border(D, design, 42, T("2019-12-30"))  # граница в 2019 году
    bad = np.append(run.train_idx(D.pr, spec.TRAIN_END), D.pr.index[D.pr["tp"] > "2018-12-31"][0])
    with pytest.raises(run.GuardError):
        run.guard_train(D.pr, bad, design, spec.TRAIN_END)  # одна пара с целью 2019 года
    monkeypatch.setattr(run, "train_idx", lambda pr, border: pr.index[pd.to_datetime(pr["date"]) <= "2019-12-30"].to_numpy())
    with pytest.raises(run.GuardError):
        run.fit_border(D, design, 42, spec.TRAIN_END)  # мутант выбора строк


# ---- замороженные слои ----------------------------------------------------------------------------------------------------------------------------------------
def test_frozen_layers_read_from_files_only_seed_w_columns(W, monkeypatch):
    seen = []
    orig = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append((str(p), k.get("columns"))), orig(p, *a, **k))[1])
    fz = frozen.read_frozen(W["files"]["frozen_json"], W["files"]["frozen_pq"])
    assert fz == FZ and seen == [(str(W["files"]["frozen_pq"]), ["seed", "w"])]  # цели (rv) файла круга 3 не читаются


def test_frozen_layers_not_reestimated_by_targets_2018_2019(W):
    """Порча целей 2018 и 2019 годов не меняет множитель и вес: они берутся из файла."""
    D = asm(W, spec.TRAIN_END)
    mods, _, design = run.train_seeds(D, spec.TRAIN_END)
    base = run.final_frames(D, mods, design, FZ)
    bad = D.pr.copy()
    late = (pd.to_datetime(bad["date"]).dt.year >= 2018).to_numpy()
    bad.loc[late, "y"] = 7.0 * bad.loc[late, "y"]
    ylog = D.ylog.copy()
    ylog[late] += np.log(7.0)
    D2 = data.Data(D.sp, bad, D.Xs, ylog, D.m, D.anchors, None)
    mods2, _, design2 = run.train_seeds(D2, spec.TRAIN_END)
    for fa, fb, s in zip(base, run.final_frames(D2, mods2, design2, FZ), spec.SEEDS):
        assert (fa["c"] == FZ[s][0]).all() and (fb["c"] == FZ[s][0]).all() and (fa["w"] == FZ[s][1]).all() and (fb["w"] == FZ[s][1]).all()
        assert np.allclose(fa["F_kl1"], fa["f"] * FZ[s][0], rtol=0, atol=0)
    t = run.rows_of_year(D, design, mods[42], 2019)
    a, b = frozen.apply(t, 1.3, 0.375, D.anchors), frozen.apply(t.assign(rv=t["rv"] * 5), 1.3, 0.375, D.anchors)
    assert (a["G"].to_numpy() == b["G"].to_numpy()).all()  # цель строк на слои не влияет


def assert_frozen(frames, fz):
    for f, s in zip(frames, sorted(fz)):
        assert (f["c"] == fz[s][0]).all() and (f["w"] == fz[s][1]).all()


def test_mutant_layers_reestimated_on_own_2018_forecasts_is_caught(W, monkeypatch):
    D = asm(W, spec.TRAIN_END)
    mods, _, design = run.train_seeds(D, spec.TRAIN_END)
    assert_frozen(run.final_frames(D, mods, design, FZ), FZ)
    own = {s: (frozen_c(D, design, mods[s]), FZ[s][1]) for s in mods}  # мутант: КЛ1 по своим прогнозам 2018 года
    assert any(own[s][0] != FZ[s][0] for s in own)
    with pytest.raises(AssertionError):
        assert_frozen(run.final_frames(D, mods, design, own), FZ)


def frozen_c(D, design, m) -> float:
    from models_v2.gl3v.lgbm_t19 import calib
    return calib.frozen_factor(chain.pool_of(run.rows_of_year(D, design, m, 2018)))


# ---- опора ----------------------------------------------------------------------------------------------------------------------------------------------------
def test_opora_sources_2018_common_2019_run(W):
    D = asm(W, spec.TRAIN_END)
    key = D.pr[["ticker", "date"]]
    y18, y19 = ((D.pr["date"].dt.year == 2018) & (D.pr["tp"] <= "2018-12-31")).to_numpy(), (D.pr["date"].dt.year == 2019).to_numpy()
    fc = key.merge(W["common"][["ticker", "date", "f"]], on=["ticker", "date"], how="left")["f"].to_numpy()
    fr = key.merge(W["run"][["ticker", "date", "f"]], on=["ticker", "date"], how="left")["f"].to_numpy()
    assert np.array_equal(D.m.loc[y18, "f"].to_numpy(), fc[y18]) and not np.allclose(fc[y18], fr[y18])
    assert np.array_equal(D.m.loc[y19, "f"].to_numpy(), fr[y19]) and not np.allclose(fc[y19], fr[y19])


def test_mutant_2018_opora_from_run_file_is_caught(W):
    """Граница общего файла 2017 (мутант «опора строк 2018 года — файл прогона») меняет источник; тест источника это ловит."""
    ok, mut = asm(W, spec.TRAIN_END), asm(W, spec.KNOWN_END)
    y18 = ((ok.pr["date"].dt.year == 2018) & (ok.pr["tp"] <= "2018-12-31")).to_numpy()
    f_common = ok.m.loc[y18, "f"].to_numpy()
    assert not np.allclose(mut.m.loc[y18, "f"].to_numpy(), f_common)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(mut.m.loc[y18, "f"].to_numpy(), f_common)


def test_run_file_read_without_rv_column_and_rv_nan(W, monkeypatch):
    seen = []
    orig = pd.read_parquet
    monkeypatch.setattr(pd, "read_parquet", lambda p, *a, **k: (seen.append((str(p), k.get("columns"))), orig(p, *a, **k))[1])
    r = data.read_run(W["files"]["run_path"], spec.TRAIN_END)
    assert "rv" not in seen[0][1] and r["rv"].isna().all() and r["date"].min() > spec.TRAIN_END


def test_opora_pit_violation_in_common_file_is_refused(W, tmp_path):
    bad = W["common"].copy()
    i = bad.index[bad["date"].dt.year == 2018][5]
    bad.loc[i, "tp_max"] = bad.loc[i, "date"]  # оценка видела цель строки
    bad.to_parquet(tmp_path / "c.parquet", index=False)
    with pytest.raises(opora.OporaError):
        data.assemble(W["prep"], spec.TRAIN_END, False, [], tmp_path / "c.parquet", W["files"]["run_path"])


# ---- dry: целей 2019 года нет ----------------------------------------------------------------------------------------------------------------------------------
def test_dry_hides_all_target_columns_after_2018_and_opening_forbidden(W):
    D = asm(W, spec.TRAIN_END)
    late = (D.pr["tp"] > "2018-12-31").to_numpy()
    assert late.sum() > 4000 and D.pr.loc[late, ["y", "y5"]].isna().all().all() and np.isnan(D.ylog[late]).all()
    assert D.pr.loc[~late, ["y", "y5"]].notna().all().all() and D.hidden is None
    with pytest.raises(RuntimeError):
        D.opened_rv()
    R = asm(W, spec.TRAIN_END, reveal=True)
    assert R.opened_rv()[late].notna().all() and R.pr.loc[late, "y"].isna().all()


def refs_of(W, tmp, fz=FZ, mutate=1.0):
    """Эталоны круга 3 для синтетики: тот же код, граница 2017, пишутся в формате файлов (VAL18_CHLENY: view, seed, date, ticker, G; T19_P: seed, date, ticker, f, F, G)."""
    D = asm(W, spec.KNOWN_END)
    mods, _, design = run.train_seeds(D, spec.KNOWN_END)
    v = [chain.val_frame(chain.pool_of(run.rows_of_year(D, design, mods[s], 2018)), D.anchors)[["date", "ticker", "G"]].assign(view="P", seed=s) for s in spec.SEEDS]
    pd.concat(v, ignore_index=True).assign(G=lambda x: x["G"] * mutate).to_parquet(tmp / "val18.parquet", index=False)
    t = [f.rename(columns={"F_kl1": "F"})[["date", "ticker", "f", "F", "G"]].assign(seed=s) for s, f in zip(spec.SEEDS, run.final_frames(D, mods, design, fz))]
    pd.concat(t, ignore_index=True).to_parquet(tmp / "t19.parquet", index=False)
    return {**W["files"], "val18": tmp / "val18.parquet", "t19": tmp / "t19.parquet"}


def test_known_answer_synthetic_and_mutants(W, tmp_path):
    refs = refs_of(W, tmp_path)
    ka = pipeline.known_answer(W["prep"], FZ, [], refs)
    assert ka["ok"] and all(v["max"] == 0.0 for v in ka["val18"].values())
    assert not pipeline.known_answer(W["prep"], {**FZ, 42: (1.5, 0.375)}, [], refs)["ok"]  # другой множитель
    bad = refs_of(W, tmp_path, mutate=1.001)
    assert not pipeline.known_answer(W["prep"], FZ, [], bad)["ok"]  # сдвиг ряда валидации на 0,1 %


def test_dry_main_no_lock_no_targets_no_losses(W, tmp_path, monkeypatch):
    refs = refs_of(W, tmp_path)
    P = gate.Paths(vorota_csv=tmp_path / "V.csv", out=tmp_path / "out")
    monkeypatch.setattr(data.Data, "opened_rv", lambda self: (_ for _ in ()).throw(AssertionError("dry открыл цели")))
    monkeypatch.setattr(chain, "m17", lambda *a, **k: (_ for _ in ()).throw(AssertionError("dry считает потери")))
    assert cli.main(["--t19", "--dry"], P, lambda root, log: W["prep"], refs) == 0
    res = json.loads((P.out / "DRY_P.json").read_text(encoding="utf-8"))
    assert res["lock"] is False and res["losses_2019_computed"] is False and not P.lock.exists() and not P.result.exists()
    assert res["n_train_by_2018"]["42"] > res["known"]["n_train_by_2017"]["42"]


# ---- ворота --t19 ---------------------------------------------------------------------------------------------------------------------------------------------
def vorota(tmp, sha, status="разрешено"):
    (tmp / "V.csv").write_text(f"candidate,status,code_sha256,date,note\n{spec.GATE_ID},{status},{sha},2026-12-07,тест\n", encoding="utf-8")
    return gate.Paths(vorota_csv=tmp / "V.csv", out=tmp / "out")


def boom(root, log):
    raise AssertionError("данные читались до отказа")


def test_gate_refuses_before_reading_data(tmp_path):
    P = gate.Paths(vorota_csv=tmp_path / "нет.csv", out=tmp_path / "out")
    assert cli.main(["--t19"], P, boom) == 3 and not P.lock.exists()
    assert cli.main(["--t19"], vorota(tmp_path, "0" * 64), boom) == 3
    assert cli.main(["--t19"], vorota(tmp_path, gate.code_sha(), "отказ"), boom) == 3
    assert cli.main(["--sha", "--dry"], P, boom) == 2 and cli.main(["--dry"], P, boom) == 2


def test_real_classes_gate_opens_once_writes_series_and_journal(W, tmp_path, monkeypatch):
    refs, calls = refs_of(W, tmp_path), {"fit": 0, "attach": 0, "xs": 0, "design": []}
    P = vorota(tmp_path, gate.code_sha())
    o_fit, o_att, o_xs = lgb.LGBMRegressor.fit, layer.attach, frozen.Ly.xs
    monkeypatch.setattr(lgb.LGBMRegressor, "fit", lambda self, *a, **k: (calls.__setitem__("fit", calls["fit"] + 1), o_fit(self, *a, **k))[1])
    monkeypatch.setattr(layer, "attach", lambda *a, **k: (calls.__setitem__("attach", calls["attach"] + 1), o_att(*a, **k))[1])
    monkeypatch.setattr(frozen.Ly, "xs", lambda *a, **k: (calls.__setitem__("xs", calls["xs"] + 1), o_xs(*a, **k))[1])
    o_design = fit.Design.__init__
    monkeypatch.setattr(fit.Design, "__init__", lambda self, *a, **k: (calls["design"].append(type(self).__module__), o_design(self, *a, **k))[1])
    assert cli.main(["--t19"], P, lambda root, log: W["prep"], refs) == 0
    assert calls["fit"] == 6 and calls["xs"] >= 6 and calls["attach"] >= 6 and set(calls["design"]) == {"models_v2.gl3v.lgbm_nh5.fit"}
    ser = pd.read_parquet(P.series)
    assert list(ser.columns) == ["date", "ticker", "tp", "rv", "F", "G", "seed"] and ser["rv"].notna().all() and set(ser["seed"]) == set(spec.SEEDS)
    res = json.loads(P.result.read_text(encoding="utf-8"))
    assert 0 < res["m17_t19_G"] < 5 and res["known_ok"] and res["code_sha256"] == gate.code_sha() and res["frozen"]["43"] == [1.31, 0.375]
    assert [json.loads(x)["what"] for x in P.openings.read_text(encoding="utf-8").splitlines()] == [spec.GATE_ID] and P.lock.exists()
    assert cli.main(["--t19"], P, boom, refs) == 3  # повтор: замок и результат


def test_gate_known_answer_mismatch_refuses_and_keeps_lock(W, tmp_path):
    refs = refs_of(W, tmp_path, mutate=1.01)
    P = vorota(tmp_path, gate.code_sha())
    with pytest.raises(pipeline.Refusal):
        cli.main(["--t19"], P, lambda root, log: W["prep"], refs)
    assert P.lock.exists() and not P.result.exists() and not P.series.exists() and not P.openings.exists()


def test_known_ok_tolerance():
    assert known.ok({1: {"keys_equal": True, "max": 1e-13}}) and not known.ok({1: {"keys_equal": True, "max": 1e-9}}) and not known.ok({1: {"keys_equal": False, "max": float("nan")}})
