"""Лист В22-H5LIN (`models_v2/gl3v/lgbm_h5n`): синтетика + мутанты. Сети и реальных данных нет (обучения — на малой синтетической панели и с малым числом деревьев)."""
from __future__ import annotations

import hashlib
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h5b import train as T5
from models_v2.gl3v.lgbm_h5c import fit as F5C, inputs as I5C
from models_v2.gl3v.lgbm_h5n import __main__ as cli, checks, fit, spec, tables
from models_v2.gl3v.t3 import eng

TICKERS = list(data.TICKERS)
DATES = pd.bdate_range("2014-06-09", "2020-12-31")
SMALL = ("AFLT", "HYDR", "IRAO", "LKOH", "MTLR", "SBER")
NT = 12  # деревьев в тестах обучения


def synth_pr(tickers, dates=DATES, seed: int = 3) -> pd.DataFrame:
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
    P, pr = synth_pr(SMALL)
    X15 = np.random.default_rng(5).normal(size=(len(pr), 15))
    X15[:, 0] = np.log(pr["rv_pit"].to_numpy())
    Xn = np.random.default_rng(6).normal(size=X15.shape)
    return fit.World(P, pr, X15, np.log(pr["y"].to_numpy() + 1e-10), Xn, np.zeros(len(pr), bool))


def fit_cfg(W, cfg_id: str, A: int = 2019, seed: int = 42):
    sp, cfg = T5.gf_spec(), spec.CONFIGS[cfg_id]
    rows, _ = fit.train_rows(cfg, W, A, sp)
    p = fit.params_for(cfg, sp, seed, A)
    p["n_estimators"] = NT
    return fit.fit_model(W.X15, W.y, rows, p, cfg), rows, p


# ---- параметры дошли до модели; мутанты «не передан» ----------------------------------------------------------------------------
def test_linear_leaves_reach_model_in_dump(W):
    m, _, _ = fit_cfg(W, "H5-70")
    s = m.booster_.model_to_string()
    n, mx = fit.n_linear_leaves(m)
    assert "is_linear=1" in s and "[linear_tree: 1]" in s and "[linear_lambda: 100]" in s
    assert n > 0 and mx > 0 and fit.model_problems(m, spec.CONFIGS["H5-70"]) == []


def test_extra_trees_and_bynode_reach_model(W):
    m, _, _ = fit_cfg(W, "H5-71")
    s = m.booster_.model_to_string()
    assert "[extra_trees: 1]" in s and "[feature_fraction_bynode: 0.5]" in s and "is_linear=1" not in s and fit.n_linear_leaves(m)[0] == 0
    assert fit.model_problems(m, spec.CONFIGS["H5-71"]) == []


def test_baseline_has_new_parameters_off(W):
    m, _, _ = fit_cfg(W, "B0W")
    s = m.booster_.model_to_string()
    assert "[extra_trees: 0]" in s and "[feature_fraction_bynode: 1]" in s and "is_linear=1" not in s and fit.model_problems(m, spec.CONFIGS["B0W"]) == []
    assert fit.model_problems(m, spec.CONFIGS["H5-70"]) and fit.model_problems(m, spec.CONFIGS["H5-71"])  # обычная модель не проходит утверждения новых параметров


@pytest.mark.parametrize("cid", ["H5-70", "H5-71"])
def test_mutant_parameter_not_passed_is_caught(W, monkeypatch, cid):
    monkeypatch.setattr(fit, "params_for", lambda cfg, sp, seed, A: F5C.params(sp, seed, A))
    with pytest.raises(AssertionError):
        fit_cfg(W, cid)


def test_mutant_lambda_not_passed_is_caught(W, monkeypatch):
    real = fit.params_for
    monkeypatch.setattr(fit, "params_for", lambda cfg, sp, seed, A: {k: v for k, v in real(cfg, sp, seed, A).items() if k != "linear_lambda"})
    with pytest.raises(AssertionError):
        fit_cfg(W, "H5-70")


def test_mutant_only_one_of_two_random_parameters_is_caught(W, monkeypatch):
    real = fit.params_for
    monkeypatch.setattr(fit, "params_for", lambda cfg, sp, seed, A: {k: v for k, v in real(cfg, sp, seed, A).items() if k != "feature_fraction_bynode"})
    with pytest.raises(AssertionError):
        fit_cfg(W, "H5-71")


def test_switched_off_path_is_gf175_call_bitwise(W):
    m, rows, p = fit_cfg(W, "B0W")
    ref = lgb.LGBMRegressor(**F5C.params(T5.gf_spec(), 42, 2019) | {"n_estimators": NT}).fit(W.X15[rows], W.y[rows])
    te = W.pr.index[W.pr["date"].dt.year == 2020].to_numpy()
    f, hi = fit.predict(m, W.X15, te)
    assert hi == 0 and np.array_equal(f, F5C.predict(ref, W.X15, te)) and np.array_equal(m.predict(W.X15[te]), ref.predict(W.X15[te]))


def test_new_parameters_change_the_forecast(W):
    te = W.pr.index[W.pr["date"].dt.year == 2020].to_numpy()
    base = fit.predict(fit_cfg(W, "B0W")[0], W.X15, te)[0]
    for cid in ("H5-70", "H5-71"):
        assert np.abs(np.log(fit.predict(fit_cfg(W, cid)[0], W.X15, te)[0] / base)).max() > 1e-3


# ---- известный ответ: линейные листья выходят за диапазон обучения ---------------------------------------------------------------
def test_linear_leaves_extrapolate_on_linear_synthetic_known_answer():
    rng = np.random.default_rng(0)
    n = 4000
    x = rng.uniform(-1, 1, (n, 15))
    y = 3.0 * x[:, 0] + rng.normal(0, 0.05, n)
    xt = rng.uniform(2, 3, (500, 15))
    yt = 3.0 * xt[:, 0]
    base = {"n_estimators": 30, "num_leaves": 4, "learning_rate": 0.2, "verbosity": -1, "n_jobs": 2, "deterministic": True, "force_row_wise": True, "random_state": 1, "min_child_samples": 43}
    err = {}
    for cid in ("B0W", "H5-70"):
        cfg = spec.CONFIGS[cid]
        m = fit.fit_model(x, y, np.arange(n), {**base, **dict(cfg.extra)}, cfg)
        err[cid] = float(np.mean((m.predict(xt) - yt) ** 2))
    assert err["H5-70"] < 0.9 * err["B0W"], err  # обычные деревья застывают на краю диапазона обучения (≈ 3), линейные продолжают прямую (при λ = 100 и 30 деревьях — заметно, не вдвое)


def test_linear_leaf_nan_falls_back_to_constant_and_training_with_nan_works():
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.uniform(-1, 1, (n, 4))
    y = 2.0 * x[:, 0] + rng.normal(0, 0.05, n)
    xn = x.copy()
    xn[rng.random(n) < 0.1, 1] = np.nan  # пропуски в обучении — не ошибка
    p = {"n_estimators": 20, "num_leaves": 4, "verbosity": -1, "n_jobs": 2, "random_state": 1, "min_child_samples": 40, "linear_tree": True, "linear_lambda": 100.0}
    m = lgb.LGBMRegressor(**p).fit(xn, y)
    q = x[:50].copy()
    q[:, 0] = np.nan  # пропуск в признаке лист-модели при прогнозе: лист отдаёт константу (конечное число, не NaN и не ошибка)
    pred, full = m.predict(q), m.predict(x[:50])
    assert np.isfinite(pred).all() and np.abs(pred - full).mean() > 0.1


def test_tree_count_is_strict_for_candidates_and_may_stop_early_only_for_control():
    rng = np.random.default_rng(2)
    X, y, rows = rng.normal(size=(500, 15)), np.zeros(500), np.arange(500)  # цель константа: разбиений с приростом нет, LightGBM останавливается раньше
    p = {"n_estimators": 30, "num_leaves": 8, "verbosity": -1, "n_jobs": 2, "random_state": 1, "min_child_samples": 20}
    with pytest.raises(AssertionError):
        fit.fit_model(X, y, rows, p, spec.CONFIGS["B0W"])
    m = fit.fit_model(X, y, rows, p, spec.CONFIGS["B0.N"])
    assert 0 < m.booster_.num_trees() < 30


def test_predict_caps_explosion_and_counts_it():
    class M:
        def predict(self, X):
            return np.array([100.0, 0.0, -100.0])
    f, hi = fit.predict(M(), np.zeros((3, 2)), np.arange(3))
    assert hi == 1 and np.isclose(f[0], np.exp(fit.Z_CLIP)) and f[1] == 1.0 and f[2] == pytest.approx(1e-10) and np.isfinite(f).all()


# ---- контроль «чужая бумага» -------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def W17():
    P, pr = synth_pr(TICKERS, pd.bdate_range("2016-06-01", "2017-06-30"))
    X = np.random.default_rng(9).normal(size=(len(pr), 15))
    return pr, X


def test_foreign_matrix_is_neighbor_same_date_and_never_own(W17):
    pr, X = W17
    Xn, miss = fit.foreign_matrix(pr, X)
    key = {(d, t): i for i, (d, t) in enumerate(zip(pr["date"], pr["ticker"]))}
    assert not miss.any()
    for i in np.random.default_rng(1).choice(len(pr), 300, replace=False):
        j = key[(pr["date"].iat[i], I5C.neighbor(pr["ticker"].iat[i]))]
        assert np.array_equal(Xn[i], X[j]) and pr["ticker"].iat[j] != pr["ticker"].iat[i] and pr["date"].iat[j] == pr["date"].iat[i]
    assert not (Xn == X).all(axis=1).any()  # своих признаков у строки контроля нет


def test_foreign_matrix_missing_neighbor_row_is_flagged_not_filled_and_late_gap_refused(W17):
    pr, X = W17
    d0 = pd.Timestamp("2016-09-14")
    bad = pr[~((pr["ticker"] == "ALRS") & (pr["date"] == d0))].reset_index(drop=True)  # у AFLT сосед — ALRS
    Xn, miss = fit.foreign_matrix(bad, X[: len(bad)])
    i = bad.index[(bad["ticker"] == "AFLT") & (bad["date"] == d0)][0]
    assert miss.sum() == 1 and miss[i] and (Xn[i] == 0).all()  # пропуск не заполняется ни чужой, ни своей строкой
    late = pr[~((pr["ticker"] == "ALRS") & (pr["date"] == pd.Timestamp("2017-03-15")))].reset_index(drop=True)
    with pytest.raises(SystemExit):
        fit.foreign_matrix(late, X[: len(late)])  # дыра в окне оценки (2017+) — отказ
    many = pr[~((pr["ticker"] == "ALRS") & (pr["date"] < pd.Timestamp("2016-09-01")))].reset_index(drop=True)
    with pytest.raises(SystemExit):
        fit.foreign_matrix(many, X[: len(many)])  # больше допустимого числа — отказ


def test_control_training_rows_drop_missing_neighbor_rows_base_does_not(W):
    miss = np.zeros(len(W.pr), bool)
    miss[W.pr.index[(W.pr["date"] < "2015-03-01")][:20]] = True
    w = W._replace(miss=miss)
    sp, A = T5.gf_spec(), 2019
    rc, nc = fit.train_rows(spec.CONFIGS["H5-70.N"], w, A, sp)
    rb, nb = fit.train_rows(spec.CONFIGS["H5-70"], w, A, sp)
    assert nb == 0 and nc == 20 and len(rb) - len(rc) == 20 and not miss[rc].any()


def test_control_uses_foreign_matrix_for_fit_and_prediction(W):
    m, rows, p = fit_cfg(W, "B0W")
    cfg = spec.CONFIGS["B0.N"]
    s = fit.step(cfg, W, 2019, 42, n_trees=NT)
    mc = lgb.LGBMRegressor(**F5C.params(T5.gf_spec(), 42, 2019) | {"n_estimators": NT}).fit(W.Xn[rows], W.y[rows])
    te = np.concatenate([W.pr.index[W.pr["date"].dt.year == Y].to_numpy() for Y in (2019, 2020)])  # порядок шага: год за годом
    assert np.array_equal(s["test"]["f"].to_numpy(), F5C.predict(mc, W.Xn, te)) and s["meta"]["n_nan"] == 0
    own = F5C.predict(m, W.X15, te)  # прогноз на своих признаках отличается: контроль действительно кормится чужим
    assert np.abs(np.log(own / s["test"]["f"].to_numpy())).max() > 1e-3


# ---- PIT, граница dev --------------------------------------------------------------------------------------------------------
def test_pit_mutant_train_rows_with_late_pairs_are_refused(W, monkeypatch):
    allrows = np.arange(len(W.pr))
    monkeypatch.setattr(F5C.eng, "make_split", lambda pr, A, sp: (allrows, np.array([], int), None, None))
    with pytest.raises(AssertionError):
        fit.train_rows(spec.CONFIGS["H5-70"], W, 2017, T5.gf_spec())


def test_guard_refuses_pairs_after_dev_cut(W):
    assert checks.guard_problems(W) == []
    late = W._replace(pr=W.pr.assign(tp=W.pr["tp"].where(W.pr.index != 5, pd.Timestamp("2022-01-03"))))
    assert any("позже границы dev" in b for b in checks.guard_problems(late))
    miss = np.zeros(len(W.pr), bool)
    miss[W.pr.index[W.pr["date"] >= "2018-01-01"][0]] = True
    assert any("окне оценки" in b for b in checks.guard_problems(W._replace(miss=miss)))


def test_reads_problems_names_forbidden_files():
    assert checks.reads_problems([{"file": "/x/features_all.parquet"}, {"file": "/x/h1a/FEATURES.parquet"}]) == []
    assert checks.reads_problems([{"file": "/x/UPR8.LG5.GF175_add_s42.parquet"}]) and checks.reads_problems([{"file": "/x/foo.parquet"}])


# ---- ключ Д5, возобновление ------------------------------------------------------------------------------------------------------
def test_key_depends_on_parameters_control_code_and_inputs():
    k = lambda cfg, code="c", d="d", seed=42, A=2019: fit.key_of(cfg, seed, A, d, code)  # noqa: E731
    c70, lin10 = spec.CONFIGS["H5-70"], spec.Config("H5-70", (("linear_tree", True), ("linear_lambda", 10.0)))
    keys = {k(c70), k(lin10), k(spec.CONFIGS["H5-70.N"]), k(spec.CONFIGS["H5-71"]), k(spec.CONFIGS["B0.N"]), k(c70, code="c2"), k(c70, d="d2"), k(c70, seed=43), k(c70, A=2021)}
    assert len(keys) == 9 and k(c70) == k(c70)


def test_run_config_resumes_and_never_overwrites(W, tmp_path, monkeypatch):
    calls = []

    def stub(cfg, w, A, seed, n_trees=None):
        calls.append((cfg.id, A, seed))
        df = pd.DataFrame({"date": [pd.Timestamp("2019-02-01")], "ticker": ["AFLT"], "rv": [1.0], "tp": [pd.Timestamp("2019-02-08")], "f": [1.0]})
        return {"test": df, "meta": {"anchor": A, "seed": seed, "n_models": 1, "fit_sec": 0.1, "n_linear_leaves": 3, "n_clipped_hi": 0}}
    monkeypatch.setattr(fit, "step", stub)
    monkeypatch.setattr(fit, "data_sha", lambda paths: "d")
    monkeypatch.setattr(fit, "code_sha", lambda: "c")
    done, total, _ = fit.run_config("H5-70", None, -1.0, tmp_path, W)
    assert (done, total, calls) == (0, 9, [])  # бюджета нет — шагов нет
    done, total, _ = fit.run_config("H5-70", None, 1e9, tmp_path, W)
    assert (done, total, len(calls)) == (9, 9, 9)
    done, total, _ = fit.run_config("H5-70", None, 1e9, tmp_path, W)
    assert (done, total, len(calls)) == (9, 9, 9)  # готовые шаги не пересчитываются
    with pytest.raises(FileExistsError):
        T5.save(stub(spec.CONFIGS["H5-70"], W, 2017, 42), "H5-70", fit.key_of(spec.CONFIGS["H5-70"], 42, 2017, "d", "c"), "d", "c", tmp_path)
    with pytest.raises(SystemExit):
        fit.run_config("B0", None, 1.0, tmp_path, W)  # готовый ряд lgbm_h5c не обучается


# ---- порядок регистрации, таблицы, тест 2019 -------------------------------------------------------------------------------------
def make_doc(tmp_path, when: str = "2026-12-05 17:10:37"):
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
    (doc / "H5-70.md").write_text("карточка изменена после регистрации")
    assert any("H5-70.md" in b for b in checks.order_problems(doc, out))
    doc, out = make_doc(tmp_path / "b")
    old = out / "H5-70.h5.s42.a2017.abcdef123456.json"
    old.write_text("{}")
    os.utime(old, (1.0, 1.0))
    assert any("раньше регистрации" in b for b in checks.order_problems(doc, out))


def test_ref_effect_known_answer_and_row_definitions():
    def frames(g):
        d = pd.DataFrame({"date": pd.to_datetime(["2019-01-02", "2019-01-03"] * 17), "ticker": [t for t in TICKERS for _ in range(2)], "rv": 1.0, "tp": pd.Timestamp("2019-01-10")})
        return [d.assign(F=g, G=g)]
    assert tables.ref_effect(frames(1.0), frames(2.0)) == pytest.approx(100.0)  # идеальный контроль против худшей справки: QLIKE 0 против 0,307
    assert tables.ref_effect(frames(2.0), frames(2.0)) == pytest.approx(0.0)
    assert tables.ref_effect(frames(4.0), frames(2.0)) < 0  # контроль хуже справки — знак минус
    assert tables.row_def("сама") is False and tables.row_def("½ с GF175") is True
    with pytest.raises(KeyError):
        tables.row_def("другая")


def test_accepted_list_reads_only_accepted_rows(tmp_path):
    assert tables.accepted_list(tmp_path) == []
    pd.DataFrame({"ступень": ["H5-70", "H5-70", "H5-71"], "строка": ["сама", "½ с GF175", "сама"], "вердикт": ["отказ (i)", "принята", "отказ (iv)"]}).to_csv(tmp_path / "STUPENI.csv", index=False)
    assert tables.accepted_list(tmp_path) == [("H5-70", "½ с GF175")]


def test_t19_refuses_unaccepted_row_without_reading_series():
    with pytest.raises(SystemExit):
        checks.t19_stage("H5-70", "сама", False, paths=None)  # paths=None: ряды не читаются


def test_cli_refuses_gate_full_unknown_and_unknown_fit_id(capsys):
    for a in (["--gate"], ["--full", "--data-root", "x", "--status"], ["--data-root", "x", "--fit", "H5-99"], ["--data-root", "x", "--nonsense"], ["--status"]):
        assert cli.main(a) == 2
    assert cli.parse(["--data-root", "R", "--fit", "H5-71.N", "--budget", "3"]) == ("--fit", "H5-71.N", "R", 180.0)
    assert spec.N_MODELS == 45 and spec.LIN_LAMBDA == 100.0 and spec.BYNODE == 0.5 and dict(spec.CONFIGS["H5-70"].extra) == {"linear_tree": True, "linear_lambda": 100.0}
    assert dict(spec.CONFIGS["H5-71"].extra) == {"extra_trees": True, "feature_fraction_bynode": 0.5} and spec.CONFIGS["H5-70.N"].extra == spec.CONFIGS["H5-70"].extra


def test_split_is_closed_by_tplus_for_every_anchor(W):
    sp = T5.gf_spec()
    for A in spec.ANCHORS:
        rows, _ = fit.train_rows(spec.CONFIGS["H5-71"], W, A, sp)
        fit_, es, _, _ = eng.make_split(W.pr, A, sp)
        assert W.pr.loc[rows, "tp"].max() <= pd.Timestamp(A - 1, 12, 31) and not np.intersect1d(rows, es).size
