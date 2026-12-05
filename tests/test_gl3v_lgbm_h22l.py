"""Тесты листа В23-LOSS (H22-96: gamma на RV + IRAO вне обучения; H22-97: веса строк по времени). Синтетика — настоящая LightGBM на малых данных, один поток. Мутанты — подмена: инвариант обязан упасть.
Главное: веса дошли до обучения (корень первого дерева = сумма весов; мутант «веса не переданы» ловится), вес зависит только от дат, gamma на синтетике с известным ожиданием даёт ожидание, а не
геометрическое среднее; пары IRAO вне обучения только у H22-96; параметры дошли до модели; непредельные прогнозы — версия не определена, не чинится. В сеть тесты не ходят; окно после 2021 не читается."""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22l import __main__ as CLI, define as D, known, store as ST, train as TR
from models_v2.gl3v.lgbm_h22n import ens
from models_v2.gl3v.lgbm_h22r import undef as UN
from models_v2.gl3v.t3c7 import fit as f7

COLS = data.feature_names("diss")
N, K = len(COLS), 2.0  # число входов (234); форма gamma-шума (дисперсия ln y = trigamma(K))


def synth_gamma(n=2400, seed=0, k=K):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N))
    mu = 0.01 * np.exp(0.6 * X[:, 0] + 0.3 * np.sin(X[:, 1]))
    return X, rng.gamma(k, mu / k), mu  # E y = mu


def make_pr(y, n):
    d = pd.bdate_range("2016-01-01", periods=n)
    return pd.DataFrame({"date": d, "tp": d + pd.Timedelta(days=30), "ticker": "A", "y": y})


def fit_env(monkeypatch, n=1200):
    monkeypatch.setattr(TR.P, "split", lambda pr_, Y: (np.arange(n // 2), np.array([], int), np.arange(n // 2, n)))
    monkeypatch.setattr(TR.DB, "check_use", lambda *a, **k: None)
    monkeypatch.setattr(D, "border_of", lambda Y: pd.Timestamp("2019-12-31"))  # даты синтетики 2016–2020: граница обучения шагов настоящая была бы раньше них


def small_params(cols, seed, Y, mono=False, n=None, **over):
    p = {"n_estimators": 60, "num_leaves": 8, "min_child_samples": 20, "random_state": seed, "n_jobs": 1, "verbosity": -1, "deterministic": True, "force_row_wise": True}
    if mono:
        p["monotone_constraints"] = f7.mono_vector(cols)
    p.update(over)
    return p


def test_spec_per_stage_member_and_off_switch():
    for member in ("F3", "MON"):
        a, b = D.spec("H22-96", member), D.spec("H22-97", member)
        assert a == {"over": {"objective": "gamma", "max_delta_step": 2.0}, "irao": True, "weights": False, "mono": member == "MON"}
        assert b == {"over": {}, "irao": False, "weights": True, "mono": member == "MON"}
        for st in D.STAGES:
            assert D.spec(st, member, on=False) == {"over": {}, "irao": False, "weights": False, "mono": member == "MON"}
    for bad in (("H22-99", "F3"), ("H22-96", "X")):
        with pytest.raises(ValueError):
            D.spec(*bad)
    assert D.expect_flags("H22-96", "F3") == {"objective": "gamma", "max_delta_step": 2.0} and D.expect_flags("H22-97", "F3") == {"objective": "regression", "max_delta_step": 0.0}
    assert D.expect_flags("H22-96", "F3", on=False) == D.expect_flags("H22-97", "MON") and D.N_INPUTS == 234


def test_time_weights_formula_known_values_depend_only_on_dates_and_refuse_future():
    b = pd.Timestamp("2015-12-31")
    d = pd.DatetimeIndex([b, b - pd.Timedelta(days=1096), b - pd.Timedelta(days=2192), b - pd.Timedelta(days=365)])
    w = D.time_weights(d, b)
    assert w[0] == 1.0 and abs(w[1] - 0.5) < 1e-4 and abs(w[2] - 0.25) < 1e-4 and abs(w[3] - 0.5 ** (365 / 365.25 / 3)) < 1e-12  # 0,5 за 3 года, 0,25 за 6
    assert (np.diff(D.time_weights(pd.bdate_range("2014-01-01", "2015-12-31"), b)) > 0).all()  # старше — легче
    assert D.border_of(2017) == b and D.border_of(2021) == pd.Timestamp("2019-12-31")
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: дата позже границы — вес > 1, то есть заглядывание вперёд
        D.time_weights(pd.DatetimeIndex([b + pd.Timedelta(days=1)]), b)
    assert D.time_weights(pd.DatetimeIndex([]), b).size == 0


def test_weights_reach_model_root_weight_equals_sum_and_mutant_without_weights_is_caught(monkeypatch):
    fit_env(monkeypatch)
    monkeypatch.setattr(TR.P, "params", small_params)
    X, y, _ = synth_gamma(1200)
    pr = make_pr(y, 1200)
    r = TR.fit_one("H22-97", "F3", pr, X, np.log(y), COLS, 2017, 42, 0)
    w = D.time_weights(pr["date"].to_numpy()[:600], D.border_of(2017))
    m = r["meta"]
    assert m["weighted"] == 1 and abs(m["w_sum"] - w.sum()) < 1e-9 and m["w_min"] == w.min() and m["w_sum"] < 600  # сумма весов меньше числа строк
    base = TR.fit_core(X[:600], np.log(y)[:600], small_params(None, 42, 2017), None)
    wtd = TR.fit_core(X[:600], np.log(y)[:600], small_params(None, 42, 2017), w)
    assert abs(TR.model_flags(base.booster_)["root_weight"] - 600) < 1e-6 and abs(TR.model_flags(wtd.booster_)["root_weight"] - w.sum()) < 1e-4 * w.sum()
    assert not np.allclose(base.predict(X[600:700]), wtd.predict(X[600:700]))  # веса меняют модель
    monkeypatch.setattr(TR, "fit_core", lambda Xu, tu, params, w_: lgb.LGBMRegressor(**params).fit(Xu, tu))  # MUTANT: веса не переданы
    with pytest.raises(ValueError, match="веса не дошли"):
        TR.fit_one("H22-97", "F3", pr, X, np.log(y), COLS, 2017, 42, 0)


def test_weights_depend_on_dates_not_on_targets(monkeypatch):
    fit_env(monkeypatch)
    monkeypatch.setattr(TR.P, "params", small_params)
    X, y, _ = synth_gamma(1200)
    cols = COLS
    a = TR.fit_one("H22-97", "MON", make_pr(y, 1200), X, np.log(y), cols, 2017, 42, 0)["meta"]
    b = TR.fit_one("H22-97", "MON", make_pr(y[::-1].copy(), 1200), X, np.log(y)[::-1].copy(), cols, 2017, 42, 0)["meta"]  # цели другие, даты те же
    assert a["w_sum"] == b["w_sum"] and a["w_min"] == b["w_min"] and a["monotone"] == 7
    pr_late = make_pr(y, 1200).assign(date=lambda d: d["date"] + pd.Timedelta(days=200), tp=lambda d: d["date"])  # даты другие
    monkeypatch.setattr(TR.D, "border_of", lambda Y: pd.Timestamp("2030-12-31"))
    c = TR.fit_one("H22-97", "MON", pr_late, X, np.log(y), cols, 2017, 42, 0)["meta"]
    assert c["w_sum"] != a["w_sum"]


def test_gamma_gives_expectation_not_geometric_mean_and_path_writes_ln_forecast(monkeypatch):
    X, _, _ = synth_gamma(2400, 1)
    mu = 0.01 * (1.0 + 0.5 * (X[:, 0] > 0))  # два уровня ожидания: легко выучить; E y = mu, форма K = 2 — геометрическое среднее на exp(ψ(2) − ln 2) = 0,76 ниже
    y = np.random.default_rng(5).gamma(K, mu / K)
    fit_env(monkeypatch, 2400)
    monkeypatch.setattr(TR.P, "params", small_params)
    pr = make_pr(y, 2400)
    monkeypatch.setattr(TR, "irao_mask", lambda pr_: np.zeros(len(pr_), bool))
    cols = COLS
    r = TR.fit_one("H22-96", "F3", pr, X, np.log(y), cols, 2017, 42, 0)
    f_gamma = np.exp(r["raw"])  # raw — ln прогноза: exp даёт ожидание RV
    f_ln = np.exp(TR.fit_core(X[:1200], np.log(y)[:1200], TR.P.params(cols, 42, 2017), None).predict(X[1200:]))
    ratio_g, ratio_l = f_gamma.mean() / mu[1200:].mean(), f_ln.mean() / mu[1200:].mean()
    assert 0.9 < ratio_g < 1.15 and ratio_l < 0.85  # gamma — ожидание (≈ 1), L2 на ln — геометрическое среднее (≈ exp(ψ(2) − ln 2) = 0,76)
    assert r["meta"]["objective"] == "gamma" and r["meta"]["max_delta_step"] == 2.0 and r["meta"]["weighted"] == 0 and np.isfinite(r["raw"]).all()
    off = TR.fit_one("H22-96", "F3", pr, X, np.log(y), cols, 2017, 42, 0, on=False)
    assert off["meta"]["objective"] == "regression" and off["meta"]["max_delta_step"] == 0.0
    assert np.array_equal(off["raw"], TR.fit_core(X[:1200], np.log(y)[:1200], TR.P.params(cols, 42, 2017), None).predict(X[1200:]))  # выключено — путь обучения без изменений, побитно


def test_gamma_flags_refused_when_not_in_model_and_nonpositive_target_refused(monkeypatch):
    X, y, _ = synth_gamma(600)
    fl_l2 = TR.model_flags(lgb.LGBMRegressor(**small_params(None, 1, 2017)).fit(X, np.log(y)).booster_)
    fl_g = TR.model_flags(lgb.LGBMRegressor(**small_params(None, 1, 2017, **D.GAMMA)).fit(X, y).booster_)
    TR.check_flags(fl_g, D.expect_flags("H22-96", "F3"))
    TR.check_flags(fl_l2, D.expect_flags("H22-97", "F3"))
    for fl, st in ((fl_l2, "H22-96"), (fl_g, "H22-97")):  # MUTANT-CAUGHT: gamma не передан / передан не туда
        with pytest.raises(ValueError, match="не дошли"):
            TR.check_flags(fl, D.expect_flags(st, "F3"))
    no_step = TR.model_flags(lgb.LGBMRegressor(**small_params(None, 1, 2017, objective="gamma")).fit(X, y).booster_)  # MUTANT: max_delta_step не передан
    with pytest.raises(ValueError):
        TR.check_flags(no_step, D.expect_flags("H22-96", "F3"))
    fit_env(monkeypatch, 1200)
    monkeypatch.setattr(TR.P, "params", small_params)
    monkeypatch.setattr(TR, "irao_mask", lambda pr_: np.zeros(len(pr_), bool))
    X2, y2, _ = synth_gamma(1200)
    y2[10] = 0.0  # нулевой RV в обучении: gamma не определена (подмены нет)
    with pytest.raises(ValueError, match="gamma"):
        TR.fit_one("H22-96", "F3", make_pr(y2, 1200), X2, np.log(y2 + 1e-10), COLS, 2017, 42, 0)
    TR.fit_one("H22-97", "F3", make_pr(y2, 1200), X2, np.log(y2 + 1e-10), COLS, 2017, 42, 0)  # у L2 на ln цель с EPS — отказа нет


def test_irao_pairs_excluded_only_at_h22_96_and_counted(monkeypatch):
    fit_env(monkeypatch)
    monkeypatch.setattr(TR.P, "params", small_params)
    X, y, _ = synth_gamma(1200, 2)
    pr = make_pr(y, 1200)
    mask = np.zeros(1200, bool)
    mask[[5, 17, 300]] = True
    mask[700] = True  # строка теста: в обучение не входит и так
    monkeypatch.setattr(TR, "irao_mask", lambda pr_: mask)
    cols = COLS
    a = TR.fit_one("H22-96", "F3", pr, X, np.log(y), cols, 2017, 42, 0)["meta"]
    b = TR.fit_one("H22-97", "F3", pr, X, np.log(y), cols, 2017, 42, 0)["meta"]
    assert a["n_irao"] == 3 and a["n_use"] == 597 and b["n_irao"] == 0 and b["n_use"] == 600  # H22-97 — те же строки, что база
    off = TR.fit_one("H22-96", "F3", pr, X, np.log(y), cols, 2017, 42, 0, on=False)["meta"]
    assert off["n_irao"] == 0 and off["n_use"] == 600
    monkeypatch.setattr(TR, "irao_mask", lambda pr_: np.zeros(1200, bool))  # MUTANT-CAUGHT: исключение не сработало — число строк обучения не упало
    assert TR.fit_one("H22-96", "F3", pr, X, np.log(y), cols, 2017, 42, 0)["meta"]["n_use"] == 600 != a["n_use"]


def test_fit_one_refuses_wrong_stage_member_b_inputs_and_rows_after_2021(monkeypatch):
    fit_env(monkeypatch)
    X, y, _ = synth_gamma(1200)
    pr = make_pr(y, 1200)
    for args in (("H22-90", "F3", 0), ("H22-96", "GF", 0), ("H22-96", "F3", 9)):
        with pytest.raises(ValueError):
            TR.fit_one(args[0], args[1], pr, X, np.log(y), COLS, 2017, 42, args[2])
    with pytest.raises(ValueError):
        TR.fit_one("H22-96", "F3", pr, X[:, :23], np.log(y), [f"c{i}" for i in range(23)], 2017, 42, 0)
    monkeypatch.undo()
    n = 1200
    d = pd.bdate_range("2016-01-01", periods=n)
    pr2 = pd.DataFrame({"date": d, "tp": pd.bdate_range("2022-01-03", periods=n), "ticker": "A", "y": y})
    monkeypatch.setattr(TR.P, "split", lambda pr_, Y: (np.arange(n // 2), np.array([], int), np.arange(n // 2, n)))
    with pytest.raises(ValueError, match="только dev|после 31.12"):
        TR.fit_one("H22-97", "F3", pr2, X, np.log(y), COLS, 2024, 42, 0)


def test_cache_key_depends_on_every_input_including_stage_parameters():
    cons = ST.cons_of("H22-96", "F3")
    k0 = ST.key_of("H22-96", "F3", 2020, 42, 3, "d", "m", "c", cons)
    assert k0 == ST.key_of("H22-96", "F3", 2020, 42, 3, "d", "m", "c", cons)
    v = [("H22-97", "F3", 2020, 42, 3, "d", "m", "c", cons), ("H22-96", "MON", 2020, 42, 3, "d", "m", "c", cons), ("H22-96", "F3", 2021, 42, 3, "d", "m", "c", cons),
         ("H22-96", "F3", 2020, 43, 3, "d", "m", "c", cons), ("H22-96", "F3", 2020, 42, 4, "d", "m", "c", cons), ("H22-96", "F3", 2020, 42, 3, "d2", "m", "c", cons),
         ("H22-96", "F3", 2020, 42, 3, "d", "m2", "c", cons), ("H22-96", "F3", 2020, 42, 3, "d", "m", "c2", cons), ("H22-96", "F3", 2020, 42, 3, "d", "m", "c", ST.cons_of("H22-97", "F3"))]
    assert len({k0, *[ST.key_of(*x) for x in v]}) == 10  # подмена любого входа, в том числе параметров ступени, — промах кэша
    assert len({ST.cons_of(s, m) for s in D.STAGES for m in D.MEMBERS}) == 4 and '"objective": "gamma"' in cons and '"weights": true' in ST.cons_of("H22-97", "MON") and "pary_sha" in cons


def test_jobs_total_unique_order_and_resume(tmp_path, monkeypatch):
    j = ST.jobs()
    assert len(j) == ST.TOTAL == 540 and len(set(j)) == 540 and ST.PER_STAGE == 270
    assert {b for *_, b in j} == set(range(9)) and {st for st, *_ in j} == set(D.STAGES) and {s for *_, s, _ in j} == set(DB.SEEDS)
    assert all(st == "H22-96" for st, *_ in j[:270]) and all(st == "H22-97" for st, *_ in j[270:])
    calls = []

    def stub(stage, member, pr, X, y, cols, Y, seed, b, cut=None, on=True):
        calls.append((stage, member, Y, seed, b))
        return {"raw": np.full(5, float(b)), "meta": {"member": member, "year": Y, "seed": seed, "b": b, "wall_s": 0.1, "max_tp_fit": "2015-12-30", "max_date_test": "2017-12-29"}}

    pr = pd.DataFrame({"ticker": ["A"] * 3, "date": pd.to_datetime(["2016-01-04", "2016-01-05", "2016-01-06"]), "y": [1.0, 2.0, 3.0]})
    mk = lambda scale: ST.Mats("root", build=lambda root: (pr, np.full((3, 2), scale), np.zeros(3), ["a", "b"]))  # noqa: E731
    monkeypatch.setattr(ST.train, "fit_one", stub)
    monkeypatch.setattr(ST.panel, "data_sha", lambda root: "dsha")
    done, total, _ = ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-96",))
    assert (done, total) == (3, 3) and len(calls) == 3 and len(list(tmp_path.glob("*.npy"))) == 3 and not list(tmp_path.glob("*.tmp"))
    ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-96",))
    assert len(calls) == 3  # готовое не пересчитывается
    ST.run("root", 0, 90, 1e9, tmp_path, mk(2.0), ("H22-96",))  # MUTANT-CAUGHT: другая матрица — другой ключ
    assert len(calls) == 6
    key = ST.key_of("H22-96", "F3", 2017, 42, 0, "dsha", mk(1.0).get("H22-96")[4], ST.code_sha(), ST.cons_of("H22-96", "F3"))
    with pytest.raises(FileExistsError):
        ST.save("H22-96", {"raw": np.zeros(2), "meta": {"member": "F3", "year": 2017, "seed": 42, "b": 0, "wall_s": 1}}, key, {}, tmp_path)


def test_overflowing_or_nonpositive_forecast_makes_version_undefined_not_repaired():
    from models_v2.gl3v.lgbm_irao import probe as P
    f = P.f_of(np.array([0.0, 800.0]))  # ln f = 800: exp переполняется — подмены нет
    assert np.isinf(f[1]) and UN.nonfinite(f) == 1
    w = {"S": {"H22-96.A8.ALL": f, "H22-97.A8.ALL": np.array([1.0, 2.0])}}
    assert UN.is_undefined(w, "H22-96") and not UN.is_undefined(w, "H22-97")
    Dd = pd.DataFrame({"ticker": ["A", "A"], "rv": [1.0, 2.0]})
    assert np.isinf(ens.own_m17(Dd, f))  # M17 не конечен — молча не пропускается
    assert UN.nonfinite(np.array([1.0, -1.0, np.nan])) == 2


def test_cli_refuses_gate_full_unknown_and_several_modes():
    for a in (["--data-root", "r", "--gate"], ["--data-root", "r", "--full", "--base"], ["--data-root", "r", "--known", "--base"], ["--data-root", "r", "--x"], ["--known"]):
        assert CLI.parse(a)[0] is None
    assert CLI.parse(["--data-root", "r", "--fit", "--worker", "1", "--workers", "5", "--budget", "9"]) == ("--fit", "r", 1, 5, 540.0) and CLI.parse(["--check-cards"])[0] == "--check-cards"


R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
need_data = pytest.mark.skipif(not (R / "data/regen/features_pit_v3.parquet").exists(), reason="нет корня данных")


@need_data
def test_real_matrix_is_current_one_irao_pairs_23_and_targets_positive():
    from models_v2.gl3v.lgbm_h22n import panel
    mats = ST.Mats(R)
    pr, X, y, cols, _ = mats.get("H22-96")
    pr0, X0, y0, cols0 = panel.build_matrix(R)
    assert cols == cols0 and np.array_equal(X, X0) and X.shape[1] == 234 and mats.get("H22-97")[4] == mats.get("H22-96")[4]
    assert pr["tp"].max() <= pd.Timestamp("2021-12-31") and (pr["y"] > 0).all()  # gamma определена на всех строках dev
    assert TR.irao_mask(pr).sum() == 23 and set(pr.loc[TR.irao_mask(pr), "ticker"]) == {"IRAO"}


def test_cards_registry_matches_files():
    if not (known.DOC / "REGISTR.md").exists():
        pytest.skip("нет REGISTR.md")
    assert [b for b in known.cards_bad() if "старше регистрации" not in b] == []
