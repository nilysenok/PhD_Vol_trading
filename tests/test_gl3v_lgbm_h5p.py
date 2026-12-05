"""Лист В21-H5P (`models_v2/gl3v/lgbm_h5p`): синтетика + мутанты. Сети и реальных данных нет (обучения — на малой синтетической панели)."""
from __future__ import annotations

import hashlib

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h5a import layer as HL
from models_v2.gl3v.lgbm_h5b import judge, train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C
from models_v2.gl3v.lgbm_h5l import frames as LFR, target as LT
from models_v2.gl3v.lgbm_h5p import __main__ as cli, blend, checks, fit, horizons, spec, tables
from models_v2.gl3v.t3 import eng
from models_v2.gl3v.upr8 import gbm

DATES = pd.bdate_range("2014-06-09", "2020-12-31")
SMALL = ("AFLT", "HYDR", "IRAO", "LKOH", "MTLR", "SBER")


def synth_panel(tickers=SMALL, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = [pd.DataFrame({"date": DATES, "ticker": t, "rv": np.exp(-8 + 0.1 * k + rng.normal(0, 0.5, len(DATES)))}) for k, t in enumerate(tickers)]
    return pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


@pytest.fixture(scope="module")
def W():
    P = synth_panel()
    P["rv_pit"] = P["rv"]
    P["y"], P["tp"] = P.groupby("ticker")["rv"].shift(-5), P.groupby("ticker")["date"].shift(-5)
    pr = P[P["y"].notna()].reset_index(drop=True)
    X15 = np.random.default_rng(5).normal(size=(len(pr), 15))
    X15[:, 0] = np.log(pr["rv_pit"].to_numpy())
    ks = sorted({k for c in spec.CONFIGS.values() for k in c.horizons})
    return fit.World(P, pr, X15, np.log(pr["y"].to_numpy() + 1e-10), {k: LT.attach_window(pr, P, k, k) for k in ks})


# ---- цель горизонта k: известный ответ вручную ------------------------------------------------------------------------------------
def test_single_horizon_target_known_answer_by_hand_and_tickers_do_not_mix():
    d = pd.bdate_range("2020-01-01", periods=12)
    rv = np.arange(1.0, 13.0)
    P = pd.concat([pd.DataFrame({"date": d, "ticker": "AFLT", "rv": rv}), pd.DataFrame({"date": d, "ticker": "SBER", "rv": rv * 100})], ignore_index=True)
    for k in (3, 5, 7):
        c = LT.window_columns(P, k, k)
        a, s = (c[c["ticker"] == t].reset_index(drop=True) for t in ("AFLT", "SBER"))
        for t in range(12 - k):
            assert np.isclose(a.loc[t, "yw"], np.log(rv[t + k] + 1e-10)) and a.loc[t, "tpw"] == d[t + k] and np.isclose(s.loc[t, "yw"], np.log(rv[t + k] * 100 + 1e-10))
        assert a["yw"].iloc[12 - k:].isna().all()  # за концом ряда бумаги — пусто, а не соседняя бумага


def test_world_horizon_5_equals_base_target_and_other_horizons_differ(W):
    y5, tp5 = W.hz[5]
    ok = np.isfinite(y5)
    assert ok.all() and np.array_equal(y5, W.y) and (tp5 == W.pr["tp"].to_numpy("datetime64[ns]")).all()
    assert not np.allclose(W.hz[3][0][np.isfinite(W.hz[3][0])], W.y[np.isfinite(W.hz[3][0])]) and len(W.hz) == 10  # горизонты 3…7 и 8…12


# ---- закрытие по дате цели t+k (PIT) и мутанты --------------------------------------------------------------------------------------
def test_stack_is_closed_by_target_date_counts_by_hand_and_late_k_dropped(W):
    sp, A = T5.gf_spec(), 2019
    _, es, _, _ = eng.make_split(W.pr, A, sp)
    fit_, _ = F5C.fit_rows(W.pr, A, sp, np.zeros(len(W.pr), bool))
    edge = LT.edge_of(W.pr, es, A)
    assert edge == pd.Timestamp(2016, 12, 31)
    st = horizons.stack(fit_, W.hz, (3, 4, 5, 6, 7), edge)
    assert horizons.problems(st, edge, pd.Timestamp(2019, 1, 1)) == [] and st.tp.max() <= np.datetime64(edge)
    for k in (3, 4, 5, 6, 7):
        yk, tpk = W.hz[k]
        want = int(np.isfinite(yk[fit_]).sum() - (tpk[fit_] > np.datetime64(edge)).sum())
        assert int((st.k == k).sum()) == want  # независимый подсчёт: конечная цель и t+k ≤ edge
    n = {k: int((st.k == k).sum()) for k in (3, 4, 5, 6, 7)}
    assert n[3] == n[4] == n[5] == len(fit_) and n[6] < n[5] and n[7] < n[6] and st.dropped == 2 * len(fit_) - n[6] - n[7]
    assert (W.pr.loc[fit_, "tp"] <= edge).all()  # у базы закрыт t+5; именно строки, у которых закрыт t+5, но не t+7, прошли бы мутант


def test_mutants_late_target_test_year_target_and_empty_target_are_caught(W):
    sp, A = T5.gf_spec(), 2019
    _, es, _, _ = eng.make_split(W.pr, A, sp)
    fit_, _ = F5C.fit_rows(W.pr, A, sp, np.zeros(len(W.pr), bool))
    edge, test_start = LT.edge_of(W.pr, es, A), pd.Timestamp(2019, 1, 1)
    clean = horizons.stack(fit_, W.hz, (3, 4, 5, 6, 7), edge)
    # мутант 1: закрытие по t+5 (все строки базы для каждого k) — пары k = 6, 7 с целью после границы обучения
    m1 = horizons.Stack(np.concatenate([fit_] * 5), np.repeat([3, 4, 5, 6, 7], len(fit_)), np.concatenate([W.hz[k][0][fit_] for k in (3, 4, 5, 6, 7)]), np.concatenate([W.hz[k][1][fit_] for k in (3, 4, 5, 6, 7)]), 0)
    assert any("после" in b for b in horizons.problems(m1, edge, test_start))
    # мутант 2: граница обучения сдвинута в год теста — в обучение попала цель тестового года
    late = horizons.stack(np.arange(len(W.pr)), W.hz, (5,), pd.Timestamp(2020, 12, 31))
    assert any("годах теста" in b for b in horizons.problems(late, pd.Timestamp(2020, 12, 31), test_start))
    # мутант 3: пустая цель / дата
    bad = clean._replace(y=np.where(np.arange(len(clean.y)) == 0, np.nan, clean.y))
    assert any("пустой" in b for b in horizons.problems(bad, edge, test_start))
    assert horizons.problems(clean, edge, test_start) == []


def test_matrices_have_k_column_and_prediction_row_is_horizon_5(W):
    st = horizons.Stack(np.array([0, 1, 2]), np.array([3, 5, 7]), np.zeros(3), np.zeros(3, "datetime64[ns]"), 0)
    X = horizons.train_matrix(W.X15, st, True)
    assert X.shape == (3, 16) and X[:, 15].tolist() == [3.0, 5.0, 7.0] and np.array_equal(X[:, :15], W.X15[[0, 1, 2]])
    assert horizons.train_matrix(W.X15, st, False).shape == (3, 15)
    Xp = horizons.predict_matrix(W.X15, np.array([4, 5]), True, spec.PREDICT_K)
    assert Xp.shape == (2, 16) and (Xp[:, 15] == 5.0).all() and spec.PREDICT_K == 5 and 5 in spec.CONFIGS["H5-65"].horizons and 5 not in spec.CONFIGS["H5-65.C"].horizons


def test_k_column_changes_the_forecast_and_dropping_it_is_caught():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, 3))
    k = rng.integers(3, 8, 4000).astype(float)
    y = (k - 3) ** 2 + 0.01 * rng.normal(size=4000)  # при k = 5 цель 4, среднее по k = 6
    p = {"n_estimators": 60, "num_leaves": 8, "min_child_samples": 20, "verbose": -1, "n_jobs": 1}
    with_k = lgb.LGBMRegressor(**p).fit(np.column_stack([X, k]), y).predict(horizons.predict_matrix(X, np.arange(200), True, 5))
    no_k = lgb.LGBMRegressor(**p).fit(X, y).predict(X[:200])
    assert abs(with_k.mean() - 4.0) < 0.3 and abs(no_k.mean() - 6.0) < 0.3  # без столбца k модель усредняет горизонты — мутант «k выброшен» заметен


# ---- обучение: обёртка = закрытый путь побитно; шаг H5-65 ---------------------------------------------------------------------------
def test_plain_wrapper_equals_lgb_fit_model_bitwise(W):
    A, seed = 2019, 42
    got = fit.step(spec.CONFIGS["B0P"], W, A, seed)
    m0, _, n_fit = gbm.lgb_fit_model(W.pr, W.X15, W.y, A, T5.gf_spec(), seed, T5.lgb_cfg())
    te = W.pr.index[W.pr["date"].dt.year.isin([2019, 2020])].to_numpy()
    assert np.array_equal(np.sort(got["test"]["f"].to_numpy()), np.sort(eng._pred(m0, W.X15, te))) and got["meta"]["n_fit"] == n_fit and got["meta"]["n_dropped_closure"] == 0


def test_h5_65_step_is_closed_has_16_inputs_175_trees_and_control_uses_later_horizons(W):
    a, c = fit.step(spec.CONFIGS["H5-65"], W, 2019, 42), fit.step(spec.CONFIGS["H5-65.C"], W, 2019, 42)
    for r in (a, c):
        assert r["meta"]["n_inputs"] == 16 and r["meta"]["n_trees"] == 175 and r["meta"]["max_tp_target"] <= "2016-12-31" and set(r["test"]["date"].dt.year) == {2019, 2020}
    assert a["meta"]["horizons"] == [3, 4, 5, 6, 7] and c["meta"]["horizons"] == [8, 9, 10, 11, 12] and a["meta"]["n_fit"] > 4 * fit.step(spec.CONFIGS["B0P"], W, 2019, 42)["meta"]["n_fit"]
    assert not np.allclose(a["test"]["f"], c["test"]["f"]) and (a["test"]["f"] > 0).all()


def test_key_depends_on_config_seed_anchor_and_data():
    ks = {c: fit.key_of(spec.CONFIGS[c], 42, 2019, "d", "c") for c in spec.CONFIGS}
    assert len(set(ks.values())) == len(ks)
    k = spec.CONFIGS["H5-65"]
    assert len({fit.key_of(k, 42, 2019, "d1", "c"), fit.key_of(k, 42, 2019, "d2", "c"), fit.key_of(k, 43, 2019, "d1", "c"), fit.key_of(k, 42, 2017, "d1", "c"), fit.key_of(k, 42, 2019, "d1", "c2")}) == 5


def test_run_config_resumes_without_retraining_and_data_change_misses_cache(W, tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "SEEDS", (42,))
    monkeypatch.setattr(spec, "ANCHORS", (2017,))
    monkeypatch.setattr(fit.LF, "data_sha", lambda paths: "D1")
    assert fit.run_config("H5-65", None, 600, tmp_path, W)[:2] == (1, 1)
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2 and fit.run_config("H5-65", None, 600, tmp_path, W)[:2] == (1, 1) and sorted(p.name for p in tmp_path.iterdir()) == files  # возобновление
    frames_, metas = fit.load_raw("H5-65", None, tmp_path)
    assert len(frames_) == 1 and metas[0]["n_inputs"] == 16 and frames_[0]["date"].dt.year.isin([2017, 2018]).all()
    monkeypatch.setattr(fit.LF, "data_sha", lambda paths: "D2")  # подмена входа при том же коде: промах кэша
    with pytest.raises(SystemExit):
        fit.load_raw("H5-65", None, tmp_path)
    assert fit.status(None, tmp_path)[2] == 1
    with pytest.raises(SystemExit):
        fit.run_config("B0", None, 1, tmp_path, W)


def test_load_refuses_series_after_dev_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(spec, "SEEDS", (42,))
    monkeypatch.setattr(fit.LF, "data_sha", lambda paths: "D")
    cfg = spec.CONFIGS["H5-65"]
    for A in spec.ANCHORS:
        key = fit.key_of(cfg, 42, A, "D")
        late = pd.Timestamp("2022-01-03") if A == 2021 else pd.Timestamp(f"{A}-06-01")
        pd.DataFrame({"date": [late], "ticker": "AFLT", "rv": 1.0, "tp": [late], "f": 1.0}).to_parquet(T5.path_of("H5-65", 42, A, key, "parquet", tmp_path))
        T5.path_of("H5-65", 42, A, key, "json", tmp_path).write_text('{"n_models": 1}')
    with pytest.raises(SystemExit):
        fit.load_raw("H5-65", None, tmp_path)


# ---- H5-61: выравнивание h1 по дню d, смесь, PIT-вес -------------------------------------------------------------------------------
def _h1_table():
    d = pd.bdate_range("2020-01-01", periods=6)
    rows = [(x, t, 1.0 + i + (10.0 if t == "SBER" else 0.0)) for i, x in enumerate(d) for t in ("AFLT", "SBER")]
    return d, pd.DataFrame(rows, columns=["date", "ticker", "f1"])


def test_h1_is_joined_by_day_d_not_shifted_and_mutants_change_result(monkeypatch):
    d, h1 = _h1_table()
    keys = pd.DataFrame({"date": [d[2], d[3]], "ticker": ["AFLT", "SBER"]})
    monkeypatch.setattr(blend, "TICKERS", ("AFLT", "SBER"))
    ln = blend.ln_h1(keys, h1)
    assert np.allclose(np.exp(ln), [3.0, 14.0])  # значение h1, сделанное на день d (не d + 1)
    assert np.allclose(np.exp(blend.ln_h1(keys, h1, lead=1)), [4.0, 15.0]) and not np.allclose(blend.ln_h1(keys, h1, lead=1), ln)  # мутант «сдвиг +1» меняет результат
    assert np.allclose(np.exp(blend.ln_h1(keys, h1, shift=1)), [13.0, 4.0])  # контроль: соседняя бумага той же даты
    far = pd.DataFrame({"date": [pd.Timestamp("2021-01-04")], "ticker": ["AFLT"]})
    assert np.isnan(blend.ln_h1(far, h1)).all()  # нет даты h1 — NaN, а не ближайшая


def test_mix_f_known_answer_and_rows_without_h1_stay_gf175():
    f, l1 = np.array([2.0, 3.0, 5.0]), np.log(np.array([8.0, 3.0, np.nan]))
    assert np.allclose(mix_ := blend.mix_f(f, l1, 0.5), [4.0, 3.0, 5.0]) and np.allclose(blend.mix_f(f, l1, 0.0), f) and np.allclose(blend.mix_f(f, l1, 1.0)[:2], [8.0, 3.0]) and np.isclose(mix_[2], 5.0, rtol=1e-12)


def test_pit_choose_uses_closed_pairs_only_and_close_by_date_mutant_leaks():
    n, k = 120, 5
    dates = pd.bdate_range("2020-01-01", periods=n)
    fr = pd.concat([pd.DataFrame({"date": dates, "ticker": t, "rv": 1.0, "tp": list(dates[k:]) + [pd.Timestamp("2030-01-01")] * k}) for t in ("A", "B", "C")], ignore_index=True)
    fr = fr.sort_values(["date", "ticker"]).reset_index(drop=True)
    cand = {0.0: np.full(len(fr), 3.0), 1.0: np.full(len(fr), 1.0)}  # a = 1 — точный прогноз, a = 0 — завышен втрое
    F, a = blend.pit_choose(fr, cand, (0.0, 1.0))
    F2, a2 = blend.pit_choose(fr, cand, (0.0, 1.0), close_by_date=True)
    assert (a[fr["date"] < dates[k + 19]] == 0).all()  # меньше 60 закрытых пар (3 бумаги × < 20 закрытых дат) — вес 0
    assert (a[fr["date"] >= dates[k + 25]] == 1.0).all() and np.allclose(F[a == 1.0], 1.0)  # закрыто > 60 пар, a = 1 лучше
    assert (a2 > a).any() and (a2[fr["date"] == dates[22]] == 1.0).all() and (a[fr["date"] == dates[22]] == 0.0).all()  # мутант видит пары до их закрытия


@pytest.fixture(scope="module")
def world_frames(W):
    pr = W.pr
    ok = pr["date"].dt.year >= 2016
    base = pr.loc[ok, ["date", "ticker"]].assign(rv=pr.loc[ok, "y"].to_numpy(), tp=pr.loc[ok, "tp"].to_numpy())
    rng = np.random.default_rng(9)
    base["f"] = base["rv"] * np.exp(rng.normal(0.2, 0.3, len(base)))
    base = base.sort_values(["date", "ticker"]).reset_index(drop=True)
    return base, HL.anchor_m252(W.P)


def test_mix_frames_identity_perfect_and_neighbor_control(W, world_frames, monkeypatch):
    base, A = world_frames
    monkeypatch.setattr(blend.S5, "SEEDS", (42,))
    ref = judge.staged_frames([base], W.P, A)[0]
    same = pd.DataFrame({"date": base["date"], "ticker": base["ticker"], "f1": base["f"]})  # h1 = GF175: смесь не меняет прогноз
    fr, miss = blend.mix_frames([base], {42: same}, W.P, A)
    assert miss == [0] and np.abs(np.log(fr[0]["G"].to_numpy() / ref["G"].to_numpy())).max() < 1e-9  # все a дают один прогноз (ничья в пределах округления): итог тот же, что у H5-7.SREZ
    best = pd.DataFrame({"date": base["date"], "ticker": base["ticker"], "f1": base["rv"]})  # «h1» знает ответ (оракул теста): PIT выбирает большой a и выигрывает
    fo, _ = blend.mix_frames([base], {42: best}, W.P, A)
    mean_loss = lambda fr_: float(judge.losses(fr_, "F")["L"].mean())  # noqa: E731  (на 6 бумагах М17 не определён)
    assert fo[0]["a"].iloc[-1] > 0.5 and mean_loss(fo) < mean_loss([ref])
    nb, _ = blend.mix_frames([base], {42: best}, W.P, A, shift=1)  # h1 чужой бумаги не знает ответа этой бумаги
    assert mean_loss(nb) > mean_loss(fo)
    none, miss0 = blend.mix_frames([base], {42: best.iloc[:0]}, W.P, A)  # нет строк h1 — смесь = GF175
    assert miss0 == [len(base)] and (none[0]["a"] == 0.0).all()


def test_rows_sama_and_half_differ_regression_of_row_definition(W, world_frames):
    base, A = world_frames
    cand = base.assign(f=base["f"].to_numpy() * np.exp(np.random.default_rng(2).normal(0, 0.3, len(base))))
    assert tables.row_def("H5-65", spec.ROW_SAMA) is False and tables.row_def("H5-65", spec.ROW_HALF) is True and tables.row_def("H5-61", spec.ROW_MIX) is False
    bs = judge.staged_frames([base], W.P, A)
    solo = LFR.row_frames([cand], [base], W.P, A, False, True, bs)[0]
    half = LFR.row_frames([cand], [base], W.P, A, True, True, bs)[0]
    assert not np.allclose(solo["G"], half["G"]) and np.allclose(half["F"].to_numpy() > 0, True)
    with pytest.raises(KeyError):
        tables.row_def("H5-65", "нет такой")


def test_rows_definition_counts_and_horizons():
    assert spec.N_MODELS == 2 * 3 * 3 == 18 and spec.STORED == ("H5-65", "H5-65.C") and spec.CONFIGS["H5-65"].horizons == (3, 4, 5, 6, 7) and spec.CONFIGS["H5-65.C"].horizons == (8, 9, 10, 11, 12)
    assert spec.CONFIGS["B0P"].horizons == (5,) and spec.CONFIGS["B0P"].kcol is False and spec.CONTROLS == {"H5-65": "H5-65.C", "H5-61": "H5-61.C"}


# ---- порядок, граница dev, чтения, тест 2019, CLI -----------------------------------------------------------------------------------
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
    (doc / "H5-65.md").write_text("изменена")
    (out / "H5-65.h5.s42.a2017.abc.json").write_text("{}")
    bad = checks.order_problems(doc, out)
    assert any("H5-65.md" in b for b in bad) and any("раньше регистрации" in b for b in bad)


def test_guard_and_reads_checks_are_alive(W):
    assert checks.guard_problems(W) == []
    late = W._replace(pr=W.pr.assign(tp=W.pr["tp"].where(W.pr.index != 0, pd.Timestamp("2022-01-03"))))
    assert any("позже границы dev" in b for b in checks.guard_problems(late))
    ok = [{"file": "/x/features_all.parquet"}, {"file": "/x/DEFEKT/PARY.csv"}, {"file": "/x/h1a/BOTH.s42.parquet"}, {"file": "/x/h1b/BOTHTR.es.s42.parquet"}, {"file": str(spec.OUT / "x")}]
    assert checks.reads_problems(ok) == []
    assert checks.reads_problems([{"file": "/x/VOROTA_REZULTAT.csv"}]) != [] and checks.reads_problems([{"file": "/x/H1-5.OBA.full.s42.parquet"}]) != [] and checks.reads_problems([{"file": "/x/GF175_add_s42.parquet"}]) != []


def test_h1_paths_are_dev_files_only():
    ps = [str(p) for p in blend.h1_paths()]
    assert len(ps) == 9 and all(("h1a/" in p or "h1b/" in p) for p in ps) and not any(b in p for p in ps for b in ("full", "_add_", "t19"))


def test_t19_refuses_unaccepted_rows_without_reading_series():
    for stage in spec.STAGES:
        with pytest.raises(SystemExit):
            checks.t19_stage(stage, spec.ROWS[stage][0][0], False, None)


def test_cli_refuses_gate_and_full_and_unknown():
    for a in (["--gate", "--data-root", "x"], ["--full", "--data-root", "x", "--status"], ["--data-root", "x", "--bogus"], ["--data-root", "x", "--fit", "B0"], ["--data-root", "x", "--fit", "B0P"]):
        assert cli.main(a) == 2
    assert cli.parse(["--data-root", "r", "--fit", "H5-65.C", "--budget", "3"]) == ("--fit", "H5-65.C", "r", 180.0) and cli.parse(["--data-root", "r", "--h61"])[0] == "--h61"
