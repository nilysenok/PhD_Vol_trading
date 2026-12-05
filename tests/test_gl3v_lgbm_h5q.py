"""Лист В23-H5LN (`models_v2/gl3v/lgbm_h5q`): синтетика + мутанты. Сети и реальных данных нет (обучения — на малой синтетической панели и с малым числом деревьев)."""
from __future__ import annotations

import hashlib
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C
from models_v2.gl3v.lgbm_h5n import fit as FN
from models_v2.gl3v.lgbm_h5q import __main__ as cli, checks, fit, spec, tables

TICKERS = list(data.TICKERS)
DATES = pd.bdate_range("2014-06-09", "2020-12-31")
SMALL = ("AFLT", "HYDR", "IRAO", "LKOH", "MTLR", "SBER")
NT = 12  # деревьев в тестах обучения


def synth_pr(tickers, dates=DATES, seed: int = 3):
    rng = np.random.default_rng(seed)
    parts = []
    for k, t in enumerate(tickers):
        rv = np.exp(-8 + 0.1 * k + rng.normal(0, 0.5, len(dates)))
        parts.append(pd.DataFrame({"date": dates, "ticker": t, "rv": rv}))
    P = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    P["rv_pit"] = P["rv"]
    P["y"], P["tp"] = P.groupby("ticker")["rv"].shift(-5), P.groupby("ticker")["date"].shift(-5)
    return P, P[P["y"].notna()].reset_index(drop=True)


@pytest.fixture(scope="module")
def W():
    """Входы — положительные «уровни волатильности» в шкале RV (e^-8 ± 1), цель связана с ln первого входа."""
    P, pr = synth_pr(SMALL)
    rng = np.random.default_rng(5)
    X15 = np.exp(-8 + rng.normal(0, 1, (len(pr), 15)))
    X15[:, 0] = pr["rv_pit"].to_numpy()
    X15[rng.random(len(pr)) < 0.17, 6] = 0.0  # нулевые скачки
    Xn = np.exp(-8 + np.random.default_rng(6).normal(0, 1, X15.shape))
    return FN.World(P, pr, X15, np.log(pr["y"].to_numpy() + 1e-10), Xn, np.zeros(len(pr), bool))


def fit_cfg(W, cid: str, A: int = 2019, seed: int = 42):
    cfg, sp = spec.CONFIGS[cid], T5.gf_spec()
    rows, _ = FN.train_rows(cfg, W, A, sp)
    p = {**F5C.params(sp, seed, A), **dict(cfg.extra), "n_estimators": NT}
    return FN.fit_model(fit.inputs(cfg, W), W.y, rows, p, cfg), rows, p


# ---- преобразование ln: правило, PIT -----------------------------------------------------------------------------------------
def test_ln_rule_zero_negative_and_known_values():
    z = fit.ln_in(np.array([[0.0, -5.0, 1e-6, 1.0, np.e - 1e-6]]))
    assert np.allclose(z, [[np.log(1e-6), np.log(1e-6), np.log(2e-6), np.log(1 + 1e-6), 1.0]]) and np.isfinite(z).all()
    assert spec.LN_EPS == 1e-6 and spec.LIN_LAMBDA == 40.0


def test_ln_is_rowwise_pit_no_sample_statistics():
    X = np.exp(np.random.default_rng(0).normal(-8, 1, (200, 15)))
    full = fit.ln_in(X)
    assert np.array_equal(full[:50], fit.ln_in(X[:50])) and np.array_equal(full[7], fit.ln_in(X[7:8])[0])  # значение строки не зависит от других строк
    future = X.copy()
    future[100:] *= 1e3  # будущие строки изменены — прошлые не меняются
    assert np.array_equal(fit.ln_in(future)[:100], full[:100])


def test_ln_mutant_sample_standardization_is_not_pit_and_is_caught():
    def mutant(X):  # подложенная ошибка: нормировка статистиками выборки
        z = np.log(np.maximum(X, 0) + 1e-6)
        return (z - z.mean(axis=0)) / z.std(axis=0)
    X = np.exp(np.random.default_rng(0).normal(-8, 1, (200, 15)))
    future = X.copy()
    future[100:] *= 1e3
    assert not np.array_equal(mutant(future)[:100], mutant(X)[:100])  # мутант зависит от будущего
    assert np.array_equal(fit.ln_in(future)[:100], fit.ln_in(X)[:100])  # настоящее преобразование — нет


def test_inputs_follow_config_raw_ln_and_control(W):
    assert fit.inputs(spec.CONFIGS["B0W"], W) is W.X15
    assert np.array_equal(fit.inputs(spec.CONFIGS["H5-72"], W), fit.ln_in(W.X15))
    assert np.array_equal(fit.inputs(spec.CONFIGS["H5-72.N"], W), fit.ln_in(W.Xn))  # контроль кормится ln чужих признаков, не своих
    assert not np.array_equal(fit.inputs(spec.CONFIGS["H5-72.N"], W), fit.inputs(spec.CONFIGS["H5-72"], W))


# ---- обычные деревья к ln безразличны (вторая база) ------------------------------------------------------------------------------
def test_trees_on_ln_inputs_have_same_splits_and_same_training_forecast(W):
    sp = T5.gf_spec()
    rows, _ = FN.train_rows(spec.CONFIGS["B0W"], W, 2019, sp)
    te = W.pr.index[W.pr["date"].dt.year == 2020].to_numpy()
    p = {**F5C.params(sp, 42, 2019), "n_estimators": NT}
    r = checks.ln_equivalence(W.X15, W.y, rows, te, p)
    assert r["same_trees"] == r["trees"] == NT and r["max_train"] <= 1e-9  # те же разбиения, прогноз строк обучения совпал
    assert r["mean_eval"] < 0.05  # строки оценки: расхождение возможно только между соседними значениями обучения (пороги)


def test_ln_equivalence_mutant_non_monotone_transform_is_caught(W, monkeypatch):
    monkeypatch.setattr(fit, "ln_in", lambda X: -np.abs(np.log(np.maximum(X, 0) + 1e-6) + 8.0) + 0.3 * np.sin(5 * X))  # не монотонно
    sp = T5.gf_spec()
    rows, _ = FN.train_rows(spec.CONFIGS["B0W"], W, 2019, sp)
    te = W.pr.index[W.pr["date"].dt.year == 2020].to_numpy()
    r = checks.ln_equivalence(W.X15, W.y, rows, te, {**F5C.params(sp, 42, 2019), "n_estimators": NT})
    assert r["same_trees"] < r["trees"] or r["max_train"] > 1e-9


# ---- линейные листья дошли до модели; мутанты «не передан» ---------------------------------------------------------------------
def test_linear_leaves_reach_model_in_dump(W):
    m, _, _ = fit_cfg(W, "H5-72")
    s = m.booster_.model_to_string()
    n, mx, med = fit.coef_stats(m)
    assert "is_linear=1" in s and "[linear_tree: 1]" in s and "[linear_lambda: 40]" in s
    assert n > 0 and mx > 0 and med > 0 and FN.model_problems(m, spec.CONFIGS["H5-72"]) == []


def test_base_ln_has_no_linear_leaves_and_fails_linear_assertions(W):
    m, _, _ = fit_cfg(W, "B0.L")
    assert "is_linear=1" not in m.booster_.model_to_string() and fit.coef_stats(m)[0] == 0
    assert FN.model_problems(m, spec.CONFIGS["H5-72"])  # обычная модель не проходит утверждения линейных листьев


def test_mutant_linear_parameters_not_passed_is_caught(W, monkeypatch):
    sp = T5.gf_spec()
    cfg = spec.CONFIGS["H5-72"]
    rows, _ = FN.train_rows(cfg, W, 2019, sp)
    for drop in ("linear_tree", "linear_lambda"):
        p = {**F5C.params(sp, 42, 2019), **{k: v for k, v in cfg.extra if k != drop}, "n_estimators": NT}
        with pytest.raises(AssertionError):
            FN.fit_model(fit.inputs(cfg, W), W.y, rows, p, cfg)


@pytest.mark.parametrize("cid", ["H5-72", "H5-72.N"])
def test_mutant_step_without_extra_parameters_is_caught(W, monkeypatch, cid):
    monkeypatch.setattr(fit, "params_for", lambda cfg, sp, seed, A: F5C.params(sp, seed, A))  # параметры не переданы в обучение шага
    with pytest.raises(AssertionError):
        fit.step(spec.CONFIGS[cid], W, 2019, 42, n_trees=NT)


def test_switched_off_path_is_gf175_call_bitwise(W):
    m, rows, p = fit_cfg(W, "B0W")
    ref = lgb.LGBMRegressor(**F5C.params(T5.gf_spec(), 42, 2019) | {"n_estimators": NT}).fit(W.X15[rows], W.y[rows])
    te = W.pr.index[W.pr["date"].dt.year == 2020].to_numpy()
    f, hi, oh, ol = fit.forecast(m, W.X15, te, rows)
    assert hi == 0 and np.array_equal(f, F5C.predict(ref, W.X15, te)) and np.array_equal(m.predict(W.X15[te]), ref.predict(W.X15[te]))


def test_ridge_on_ln_inputs_keeps_coefficients_alive_unlike_raw_scale(W):
    """Причина пустой проверки H5-70: на сырых входах (шкала e^-8) ридж давит коэффициенты; на ln они живые."""
    sp, cfg = T5.gf_spec(), spec.CONFIGS["H5-72"]
    rows, _ = FN.train_rows(cfg, W, 2019, sp)
    p = {**F5C.params(sp, 42, 2019), **dict(cfg.extra), "n_estimators": NT}
    on_raw = FN.fit_model(W.X15, W.y, rows, p, cfg)
    on_ln = FN.fit_model(fit.ln_in(W.X15), W.y, rows, p, cfg)
    assert fit.coef_stats(on_ln)[1] > 20 * fit.coef_stats(on_raw)[1]


def test_new_parameters_change_the_forecast(W):
    te = W.pr.index[W.pr["date"].dt.year == 2020].to_numpy()
    (mb, rb, _), (mc, rc, _) = fit_cfg(W, "B0.L"), fit_cfg(W, "H5-72")
    base = fit.forecast(mb, fit.ln_in(W.X15), te, rb)[0]
    assert np.abs(np.log(fit.forecast(mc, fit.ln_in(W.X15), te, rc)[0] / base)).max() > 1e-3


# ---- известный ответ: линейные листья выходят за диапазон обучения, и это видно в счётчике ------------------------------------------
def test_linear_leaves_extrapolate_on_linear_synthetic_and_out_of_range_counted():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.uniform(-1, 1, (n, 15))
    y = 3.0 * x[:, 0] + rng.normal(0, 0.05, n)
    xt = rng.uniform(2, 3, (500, 15))
    yt = 3.0 * xt[:, 0]
    base = {"n_estimators": 30, "num_leaves": 4, "learning_rate": 0.2, "verbosity": -1, "n_jobs": 2, "deterministic": True, "force_row_wise": True, "random_state": 1, "min_child_samples": 43}
    err, out = {}, {}
    for cid in ("B0W", "H5-72"):
        cfg = spec.CONFIGS[cid]
        m = FN.fit_model(x, y, np.arange(n), {**base, **dict(cfg.extra)}, cfg)
        err[cid] = float(np.mean((m.predict(xt) - yt) ** 2))
        out[cid] = fit.forecast(m, np.vstack([x, xt]), np.arange(n, n + 500), np.arange(n))[2]
    assert err["H5-72"] < 0.9 * err["B0W"], err
    assert out["H5-72"] > 400 and out["B0W"] == 0  # линейные выходят за диапазон обучения (почти все строки), обычные деревья — нет


def test_forecast_caps_explosion_and_counts_out_of_range():
    class M:
        def predict(self, X):
            return np.where(X[:, 0] > 5, 100.0, np.where(X[:, 0] < -5, -100.0, X[:, 0]))
    X = np.array([[0.0], [1.0], [10.0], [-10.0], [0.5]])
    f, hi, oh, ol = fit.forecast(M(), X, np.array([2, 3, 4]), np.array([0, 1, 4]))
    assert hi == 1 and oh == 1 and ol == 1 and np.isclose(f[0], np.exp(fit.Z_CLIP)) and f[2] > 0 and np.isfinite(f).all()


def test_step_meta_has_diagnostics_and_unpredictable_forecast_is_refused(W, monkeypatch):
    s = fit.step(spec.CONFIGS["H5-72"], W, 2019, 42, n_trees=NT)
    mt = s["meta"]
    assert mt["n_linear_leaves"] > 0 and mt["max_abs_coef"] > 0 and mt["n_eval"] == len(s["test"]) and mt["ln"] is True and mt["n_nan"] == 0
    monkeypatch.setattr(fit, "forecast", lambda m, X, te, rows: (np.full(len(te), np.nan), 0, 0, 0))
    with pytest.raises(SystemExit):
        fit.step(spec.CONFIGS["H5-72"], W, 2019, 42, n_trees=NT)  # не определённая версия не чинится подменой


# ---- контроль «чужая бумага» -------------------------------------------------------------------------------------------------
def test_control_uses_foreign_ln_matrix_for_fit_and_prediction(W):
    cfg = spec.CONFIGS["H5-72.N"]
    s = fit.step(cfg, W, 2019, 42, n_trees=NT)
    own = fit.step(spec.CONFIGS["H5-72"], W, 2019, 42, n_trees=NT)
    assert s["meta"]["n_nan"] == 0 and s["meta"]["ln"] is True
    assert np.abs(np.log(own["test"]["f"].to_numpy() / s["test"]["f"].to_numpy())).max() > 1e-3  # контроль действительно кормится чужим


def test_control_training_rows_drop_missing_neighbor_rows_candidate_does_not(W):
    miss = np.zeros(len(W.pr), bool)
    miss[W.pr.index[(W.pr["date"] < "2015-03-01")][:20]] = True
    w = W._replace(miss=miss)
    rc, nc = FN.train_rows(spec.CONFIGS["H5-72.N"], w, 2019, T5.gf_spec())
    rb, nb = FN.train_rows(spec.CONFIGS["H5-72"], w, 2019, T5.gf_spec())
    assert nb == 0 and nc == 20 and len(rb) - len(rc) == 20 and not miss[rc].any()


def test_pit_mutant_train_rows_with_late_pairs_are_refused(W, monkeypatch):
    allrows = np.arange(len(W.pr))
    monkeypatch.setattr(F5C.eng, "make_split", lambda pr, A, sp: (allrows, np.array([], int), None, None))
    with pytest.raises(AssertionError):
        FN.train_rows(spec.CONFIGS["H5-72"], W, 2017, T5.gf_spec())


def test_reads_problems_names_forbidden_files():
    assert checks.reads_problems([{"file": "/x/features_all.parquet"}, {"file": "/x/h1a/FEATURES.parquet"}]) == []
    assert checks.reads_problems([{"file": "/x/UPR8.LG5.GF175_add_s42.parquet"}]) and checks.reads_problems([{"file": "/x/foo.parquet"}])


# ---- ключ Д5, возобновление ------------------------------------------------------------------------------------------------------
def test_key_depends_on_parameters_scale_control_code_and_inputs():
    k = lambda cfg, code="c", d="d", seed=42, A=2019: fit.key_of(cfg, seed, A, d, code)  # noqa: E731
    c72, lam = spec.CONFIGS["H5-72"], spec.Config("H5-72", (("linear_tree", True), ("linear_lambda", 10.0)))
    keys = {k(c72), k(lam), k(spec.CONFIGS["H5-72.N"]), k(spec.CONFIGS["B0.L"]), k(spec.Config("H5-72", spec.EXTRA_LIN, ln=False)), k(c72, code="c2"), k(c72, d="d2"), k(c72, seed=43), k(c72, A=2021)}
    assert len(keys) == 9 and k(c72) == k(c72)


def test_run_config_resumes_and_never_overwrites(W, tmp_path, monkeypatch):
    calls = []

    def stub(cfg, w, A, seed, n_trees=None):
        calls.append((cfg.id, A, seed))
        df = pd.DataFrame({"date": [pd.Timestamp("2019-02-01")], "ticker": ["AFLT"], "rv": [1.0], "tp": [pd.Timestamp("2019-02-08")], "f": [1.0]})
        return {"test": df, "meta": {"anchor": A, "seed": seed, "n_models": 1, "fit_sec": 0.1, "n_linear_leaves": 3, "n_clipped_hi": 0, "n_out_hi": 0, "n_out_lo": 0}}
    monkeypatch.setattr(fit, "step", stub)
    monkeypatch.setattr(fit, "data_sha", lambda paths: "d")
    monkeypatch.setattr(fit, "code_sha", lambda: "c")
    assert fit.run_config("H5-72", None, -1.0, tmp_path, W)[:2] == (0, 9) and calls == []
    assert fit.run_config("H5-72", None, 1e9, tmp_path, W)[:2] == (9, 9) and len(calls) == 9
    assert fit.run_config("H5-72", None, 1e9, tmp_path, W)[:2] == (9, 9) and len(calls) == 9  # готовые шаги не пересчитываются
    with pytest.raises(FileExistsError):
        T5.save(stub(spec.CONFIGS["H5-72"], W, 2017, 42), "H5-72", fit.key_of(spec.CONFIGS["H5-72"], 42, 2017, "d", "c"), "d", "c", tmp_path)
    for cid in ("B0", "B0.N", "B0W"):
        with pytest.raises(SystemExit):
            fit.run_config(cid, None, 1.0, tmp_path, W)  # готовые ряды и проверка пути не обучаются


# ---- порядок регистрации, таблицы, тест 2019, CLI ------------------------------------------------------------------------------------
def make_doc(tmp_path, when: str = "2026-12-05 17:37:39"):
    doc, out = tmp_path / "doc", tmp_path / "out"
    doc.mkdir(parents=True)
    out.mkdir(parents=True)
    rows = []
    for cid, fn in checks.REG_IDS.items():
        (doc / fn).write_text(f"карточка {cid}")
        rows.append(f"| {cid} | `{fn}` | {hashlib.sha256((doc / fn).read_bytes()).hexdigest()} | {when} MSK |")
    (doc / "REGISTR.md").write_text("\n".join(rows))
    return doc, out


def test_order_problems_detect_edited_card_and_early_training_file(tmp_path):
    doc, out = make_doc(tmp_path)
    assert checks.order_problems(doc, out) == []
    (doc / "H5-72.md").write_text("карточка изменена после регистрации")
    assert any("H5-72.md" in b for b in checks.order_problems(doc, out))
    doc, out = make_doc(tmp_path / "b")
    old = out / "H5-72.h5.s42.a2017.abcdef123456.json"
    old.write_text("{}")
    os.utime(old, (1.0, 1.0))
    assert any("раньше регистрации" in b for b in checks.order_problems(doc, out))


def test_real_registration_matches_card_files():
    assert checks.order_problems(out=spec.OUT / "_net_takogo_kataloga") == []  # sha карточки и плана = REGISTR.md


def test_mean_dln_known_answer_and_key_mismatch():
    a = pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2019-01-03"]), "ticker": "A", "f": [1.0, 2.0]})
    b = a.assign(f=[np.e, 2.0])
    assert tables.mean_dln([a], [b]) == pytest.approx(0.5) and tables.mean_dln([a], [a]) == 0.0
    with pytest.raises(AssertionError):
        tables.mean_dln([a], [b.assign(ticker="B")])


def test_diagnostics_counts_and_known_values():
    meta = lambda hi, lo, cl: [{"n_eval": 100, "max_abs_coef": 0.5, "median_abs_coef": 0.1, "n_linear_leaves": 7, "n_out_hi": hi, "n_out_lo": lo, "n_clipped_hi": cl} for _ in range(9)]  # noqa: E731
    fr = pd.DataFrame({"date": pd.to_datetime(["2019-01-02"]), "ticker": "A", "f": [1.0]})
    d = tables.diagnostics({k: [fr] for k in ("B0", "B0.N", "B0.L", "H5-72", "H5-72.N")}, {"H5-72": meta(3, 1, 0), "H5-72.N": meta(0, 0, 0), "B0.L": meta(0, 0, 0)})
    v = dict(zip(d["что"], d["значение"]))
    assert v["H5-72: прогнозов оценки выше диапазона обучения"] == 27 and v["H5-72: прогнозов оценки ниже диапазона обучения"] == 9 and v["H5-72: прогнозов оценки всего (9 шагов)"] == 900
    assert v["среднее |Δ ln f|: H5-72 к B0.L"] == 0.0 and v["H5-72: макс |β| листьев"] == 0.5


def test_ref_effect_known_answer_and_row_definitions():
    def frames(g):
        d = pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2019-01-03"] * 17), "ticker": [t for t in TICKERS for _ in range(2)], "rv": 1.0, "tp": pd.Timestamp("2019-01-10")})
        return [d.assign(F=g, G=g)]
    assert tables.ref_effect(frames(1.0), frames(2.0)) == pytest.approx(100.0)
    assert tables.ref_effect(frames(4.0), frames(2.0)) < 0  # контроль хуже справки — знак минус
    assert tables.row_def("сама") is False and tables.row_def("½ с GF175") is True
    with pytest.raises(KeyError):
        tables.row_def("другая")


def test_accepted_list_reads_only_accepted_rows(tmp_path):
    assert tables.accepted_list(tmp_path) == []
    pd.DataFrame({"ступень": ["H5-72", "H5-72"], "строка": ["сама", "½ с GF175"], "вердикт": ["отказ (i)", "принята"]}).to_csv(tmp_path / "STUPENI.csv", index=False)
    assert tables.accepted_list(tmp_path) == [("H5-72", "½ с GF175")]


def test_t19_refuses_unaccepted_row_without_reading_series():
    with pytest.raises(SystemExit):
        checks.t19_stage("H5-72", "сама", False, paths=None)  # paths=None: ряды не читаются


def test_cli_refuses_gate_full_unknown_and_unknown_fit_id():
    for a in (["--gate"], ["--full", "--data-root", "x", "--status"], ["--data-root", "x", "--fit", "H5-99"], ["--data-root", "x", "--fit", "B0.N"], ["--data-root", "x", "--nonsense"], ["--status"]):
        assert cli.main(a) == 2
    assert cli.parse(["--data-root", "R", "--fit", "H5-72.N", "--budget", "3"]) == ("--fit", "H5-72.N", "R", 180.0)
    assert spec.N_MODELS == 27 and dict(spec.CONFIGS["H5-72"].extra) == {"linear_tree": True, "linear_lambda": 40.0} and spec.CONFIGS["H5-72.N"].extra == spec.CONFIGS["H5-72"].extra
    assert spec.CONFIGS["B0.L"].extra == () and spec.CONFIGS["B0.L"].ln and not spec.CONFIGS["B0W"].ln
