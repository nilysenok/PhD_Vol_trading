"""Тесты листа В22-REG (H22-90: feature_fraction_bynode + extra_trees; H22-91: линейные листья). Синтетика — всегда (настоящая LightGBM на малых данных, один поток). Мутанты — подмена: инвариант обязан упасть.
Главное: параметры действительно дошли до обученной модели (строка модели и дамп: extra_trees, feature_fraction_bynode, linear_tree, листья с коэффициентами), мутант «параметр не передан» ловится,
монотонность MON при линейных листьях действует на сетке, отказ при t⁺ > 2021-12-31. В сеть тесты не ходят; окно после 2021 не читается.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22r import define as D, known, score as SC, store as ST, train as TR
from models_v2.gl3v.t3c7 import fit as f7

COLS = data.feature_names("diss")
OWN = [c for c in COLS if c in data.OWN_FEATURES]
N, N23 = len(COLS), len(OWN)
COLS_OF = {"H22-90": COLS, "H22-91": OWN}


def synth(ncol, n=1500, seed=0, decreasing=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, ncol))
    y = (-2.0 if decreasing else 2.0) * X[:, 0] + np.sin(X[:, 1]) + 0.5 * X[:, 2] * X[:, 3] + rng.normal(0, 0.1, n)
    return X, y


def params(**over):
    return {"n_estimators": 25, "num_leaves": 8, "min_child_samples": 20, "random_state": 1, "n_jobs": 1, "verbosity": -1, "deterministic": True, "force_row_wise": True, **over}


def test_fit_args_per_stage_member_and_off_switch():
    for member in ("F3", "MON"):
        assert D.fit_args("H22-90", member) == (member == "MON", {"feature_fraction_bynode": 0.5, "extra_trees": True})  # MON сохраняет монотонность 7
        assert D.fit_args("H22-91", member) == (member == "MON", {"linear_tree": True, "linear_lambda": 1e-6} if member == "F3" else {})  # MON — без линейных листьев (монотонность)
        assert D.fit_args("H22-90", member, on=False) == (member == "MON", {}) == D.fit_args("H22-91", member, on=False)  # выключено — действующий член
    assert D.linear_expected("H22-91", "F3") and not D.linear_expected("H22-91", "MON") and not D.linear_expected("H22-90", "F3") and not D.linear_expected("H22-91", "F3", on=False)
    for bad in (("H22-99", "F3"), ("H22-90", "X")):
        with pytest.raises(ValueError):
            D.fit_args(*bad)
    assert D.FIT_ORDER[0] == "H22-91" and set(D.FIT_ORDER) == set(D.STAGES) and D.N_INPUTS == {"H22-90": 234, "H22-91": 23} and len(COLS) == 234 and len(OWN) == 23


def test_parameters_reach_model_by_model_string_and_dump_and_mutant_caught():
    X, y = synth(N23)
    on = lgb.LGBMRegressor(**params(**D.EXTRA["H22-91"])).fit(X, y)
    fl = TR.model_flags(on.booster_)
    assert fl["linear_tree"] == 1 and abs(fl["linear_lambda"] - 1e-6) < 1e-18 and fl["lin_trees"] > 0 and fl["lin_leaves"] > 0 and fl["leaves"] >= fl["lin_leaves"]
    TR.check_flags(fl, D.expect_flags("H22-91", "F3"), True)
    dump = on.booster_.dump_model()["tree_info"]  # независимый разбор: листья с коэффициентами по дампу
    leaves_dump = 0
    for t in dump:
        stack = [t["tree_structure"]]
        while stack:
            nd = stack.pop()
            if "leaf_value" in nd or "leaf_index" in nd and "split_feature" not in nd:
                leaves_dump += bool(nd.get("leaf_features"))
            else:
                stack += [nd["left_child"], nd["right_child"]]
    assert leaves_dump == fl["lin_leaves"] > 0
    off = lgb.LGBMRegressor(**params()).fit(X, y)  # MUTANT: параметр не передан
    fo = TR.model_flags(off.booster_)
    assert fo["linear_tree"] == 0 and fo["lin_leaves"] == 0 and fo["lin_trees"] == 0
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: линейных листьев нет, а ступень их ожидает
        TR.check_flags(fo, D.expect_flags("H22-91", "F3"), True)
    with pytest.raises(ValueError):  # линейные листья есть там, где их быть не должно (ступень H22-90 / MON ступени H22-91)
        TR.check_flags(fl, D.expect_flags("H22-90", "F3"), False)
    with pytest.raises(ValueError):
        TR.check_flags(fl, D.expect_flags("H22-91", "MON"), False)
    X2, y2 = synth(N)
    e90 = lgb.LGBMRegressor(**params(**D.EXTRA["H22-90"])).fit(X2, y2)
    f90 = TR.model_flags(e90.booster_)
    assert f90["extra_trees"] == 1 and f90["feature_fraction_bynode"] == 0.5 and f90["lin_leaves"] == 0
    TR.check_flags(f90, D.expect_flags("H22-90", "MON"), False)
    f_off = TR.model_flags(lgb.LGBMRegressor(**params()).fit(X2, y2).booster_)
    with pytest.raises(ValueError, match="extra_trees"):  # MUTANT-CAUGHT: ни extra_trees, ни bynode не переданы
        TR.check_flags(f_off, D.expect_flags("H22-90", "F3"), False)
    only_bynode = TR.model_flags(lgb.LGBMRegressor(**params(extra_trees=True)).fit(X2, y2).booster_)  # MUTANT: передан только extra_trees
    with pytest.raises(ValueError, match="feature_fraction_bynode"):
        TR.check_flags(only_bynode, D.expect_flags("H22-90", "F3"), False)
    assert f_off["extra_trees"] == 0 and f_off["feature_fraction_bynode"] == 1.0
    assert not np.allclose(e90.predict(X2[:50]), lgb.LGBMRegressor(**params()).fit(X2, y2).predict(X2[:50]))  # параметры действительно меняют модель


def test_missing_flag_in_model_string_is_refused_not_passed_silently():
    X, y = synth(N23)
    fl = TR.model_flags(lgb.LGBMRegressor(**params(**D.EXTRA["H22-91"])).fit(X, y).booster_)
    del fl["linear_lambda"]  # MUTANT: параметр не найден в строке модели
    with pytest.raises(ValueError, match="linear_lambda"):
        TR.check_flags(fl, D.expect_flags("H22-91", "F3"), True)


def test_off_switch_flags_expect_plain_member():
    X, y = synth(N23)
    fl = TR.model_flags(lgb.LGBMRegressor(**params()).fit(X, y).booster_)
    TR.check_flags(fl, D.expect_flags("H22-91", "F3", on=False), False)
    with pytest.raises(ValueError):
        TR.check_flags(TR.model_flags(lgb.LGBMRegressor(**params(**D.EXTRA["H22-91"])).fit(X, y).booster_), D.expect_flags("H22-91", "F3", on=False), False)  # выключено, а линейные листья остались


def mono_grid_violations(model, cols, rng, idx, n_base=30, n_grid=30):
    base = rng.normal(size=(n_base, len(cols)))
    grid = np.linspace(-3, 3, n_grid)
    bad = 0
    for j in idx:
        for r in base:
            Z = np.tile(r, (n_grid, 1))
            Z[:, j] = grid
            bad += int((np.diff(model.predict(Z)) < -1e-9).any())
    return bad


def test_monotonicity_holds_with_constant_leaves_and_linear_leaves_break_it_so_mon_stays_constant():
    """Основание решения H22-91 «MON без линейных листьев»: на LightGBM 4.6.0 параметры принимаются вместе, но линейные листья нарушают монотонность."""
    mono = f7.mono_vector(OWN)
    idx = [OWN.index(c) for c in f7.MONO]
    assert sum(mono) == 7 and OWN.index("rv") == idx[0]
    X, y = synth(N23, decreasing=True)  # данные убывают по rv: ограничение +1 обязано держать прогноз неубывающим
    const = lgb.LGBMRegressor(**params(monotone_constraints=mono)).fit(X, y)
    lin = lgb.LGBMRegressor(**params(monotone_constraints=mono, **D.EXTRA["H22-91"])).fit(X, y)
    free = lgb.LGBMRegressor(**params()).fit(X, y)  # MUTANT: монотонность не передана
    assert TR.model_flags(const.booster_)["monotone"] == 7 == TR.model_flags(lin.booster_)["monotone"] and TR.model_flags(lin.booster_)["lin_leaves"] > 0
    assert mono_grid_violations(const, OWN, np.random.default_rng(3), idx) == 0  # листья-константы: на сетке по всем 7 столбцам нарушений нет
    assert mono_grid_violations(free, OWN, np.random.default_rng(3), idx[:1]) > 0  # MUTANT-CAUGHT: без ограничения нарушения на сетке есть
    assert mono_grid_violations(lin, OWN, np.random.default_rng(3), idx) > 0  # линейные листья монотонность нарушают: совместимость, заявленная в параметрах, не действует


def fake_fit_model(pr, X, y, cols, Y, seed, drop=None, mono=False, **over):
    """Заглушка `probe.fit_model`: настоящая LightGBM на малых данных; параметры — ровно те, что передал код ступени."""
    n = len(X) // 2
    p = params(random_state=seed, **({"monotone_constraints": f7.mono_vector(cols)} if mono else {}))
    p.update(over)
    m = lgb.LGBMRegressor(**p).fit(X[:n], y[:n])
    return {"m": m, "use": np.arange(n), "test": np.arange(n, len(X)), "raw": m.predict(X[n:]), "n_trees": int(m.booster_.num_trees()), "wall_s": 0.0}


def fit_env(monkeypatch, n=1500, tp_start="2016-02-01"):
    pr = pd.DataFrame({"date": pd.bdate_range("2016-01-01", periods=n), "tp": pd.bdate_range(tp_start, periods=n)})
    monkeypatch.setattr(TR.P, "fit_model", fake_fit_model)
    monkeypatch.setattr(TR.P, "split", lambda pr_, Y: (np.arange(n // 2), np.array([], int), np.arange(n // 2, n)))
    return pr


def test_fit_one_passes_parameters_for_both_members_and_stages_and_mutant_caught(monkeypatch):
    pr = fit_env(monkeypatch)
    monkeypatch.setattr(TR.DB, "check_use", lambda *a, **k: None)
    for stage in D.STAGES:
        cols = COLS_OF[stage]
        X, y = synth(len(cols))
        for member in D.MEMBERS:
            m = TR.fit_one(stage, member, pr, X, y, cols, 2017, 42, 0)["meta"]
            assert m["n_inputs"] == D.N_INPUTS[stage] and m["monotone"] == (7 if member == "MON" else 0), (stage, member)
            lin = stage == "H22-91" and member == "F3"  # MON ступени H22-91 — без линейных листьев (монотонность)
            assert (m["extra_trees"], m["ffbn"], m["linear_tree"]) == ((1, 0.5, 0) if stage == "H22-90" else (0, 1.0, int(lin))) and (m["lin_leaves"] > 0) == lin
        off = TR.fit_one(stage, "F3", pr, X, y, cols, 2017, 42, 0, on=False)["meta"]
        assert off["extra_trees"] == 0 and off["linear_tree"] == 0 and off["lin_leaves"] == 0 and off["ffbn"] == 1.0  # выключено — действующий член
    monkeypatch.setattr(D, "fit_args", lambda stage, member, on=True: (member == "MON", {}))  # MUTANT: параметры ступени не переданы
    for stage in D.STAGES:
        X, y = synth(len(COLS_OF[stage]))
        with pytest.raises(ValueError, match="не дошёл|линейные листья"):  # MUTANT-CAUGHT: само обучение отказывает
            TR.fit_one(stage, "F3", pr, X, y, COLS_OF[stage], 2017, 42, 0)


def test_fit_one_refuses_wrong_stage_member_b_inputs_and_rows_after_2021(monkeypatch):
    pr = fit_env(monkeypatch)
    X, y = synth(N)
    monkeypatch.setattr(TR.DB, "check_use", lambda *a, **k: None)
    for args in (("H22-99", "F3", 0), ("H22-90", "GF", 0), ("H22-90", "F3", 9)):
        with pytest.raises(ValueError):
            TR.fit_one(args[0], args[1], pr, X, y, COLS, 2017, 42, args[2])
    with pytest.raises(ValueError):  # число входов не равно определению ступени (23 вместо 234)
        TR.fit_one("H22-90", "F3", pr, X[:, :N23], y, OWN, 2017, 42, 0)
    monkeypatch.undo()
    pr2 = fit_env(monkeypatch, tp_start="2022-01-03")  # строки с t⁺ в 2022: настоящая проверка PIT отказывает (шаг 2024: окно обучения допускает, окно dev — нет)
    with pytest.raises(ValueError, match="только dev|после 31.12"):
        TR.fit_one("H22-90", "F3", pr2, X, y, COLS, 2024, 42, 0)
    with pytest.raises(ValueError):  # b > 0 проходит ту же проверку
        TR.fit_one("H22-91", "F3", pr2, synth(N23)[0], y, OWN, 2024, 42, 0)


def test_cache_key_depends_on_every_input_including_stage_parameters():
    cons = ST.cons_of("H22-90", "F3")
    k0 = ST.key_of("H22-90", "F3", 2020, 42, 3, "d", "m", "c", cons)
    assert k0 == ST.key_of("H22-90", "F3", 2020, 42, 3, "d", "m", "c", cons)
    v = [("H22-91", "F3", 2020, 42, 3, "d", "m", "c", cons), ("H22-90", "MON", 2020, 42, 3, "d", "m", "c", cons), ("H22-90", "F3", 2021, 42, 3, "d", "m", "c", cons),
         ("H22-90", "F3", 2020, 43, 3, "d", "m", "c", cons), ("H22-90", "F3", 2020, 42, 4, "d", "m", "c", cons), ("H22-90", "F3", 2020, 42, 3, "d2", "m", "c", cons),
         ("H22-90", "F3", 2020, 42, 3, "d", "m2", "c", cons), ("H22-90", "F3", 2020, 42, 3, "d", "m", "c2", cons), ("H22-90", "F3", 2020, 42, 3, "d", "m", "c", ST.cons_of("H22-91", "F3"))]
    assert len({k0, *[ST.key_of(*x) for x in v]}) == 10  # подмена любого входа, в том числе параметров ступени, — промах кэша
    assert len({ST.cons_of(s, m) for s in D.STAGES for m in D.MEMBERS}) == 4 and '"extra_trees": true' in cons and '"mono7": false' in cons and '"mono7": true' in ST.cons_of("H22-91", "MON")


def test_jobs_total_unique_order_and_resume(tmp_path, monkeypatch):
    j = ST.jobs()
    assert len(j) == ST.TOTAL == 540 and len(set(j)) == 540 and ST.PER_STAGE == 270
    assert {b for *_, b in j} == set(range(9)) and {st for st, *_ in j} == set(D.STAGES) and {m for _, m, *_ in j} == {"F3", "MON"} and {s for *_, s, _ in j} == set(DB.SEEDS)
    assert all(st == "H22-91" for st, *_ in j[:270]) and all(st == "H22-90" for st, *_ in j[270:])  # H22-91 первой
    calls = []

    def stub(stage, member, pr, X, y, cols, Y, seed, b, cut=None, on=True):
        calls.append((stage, member, Y, seed, b))
        return {"raw": np.full(5, float(b)), "meta": {"member": member, "year": Y, "seed": seed, "b": b, "wall_s": 0.1, "max_tp_fit": "2015-12-30", "max_date_test": "2017-12-29"}}

    pr = pd.DataFrame({"ticker": ["A"] * 3, "date": pd.to_datetime(["2016-01-04", "2016-01-05", "2016-01-06"]), "y": [1.0, 2.0, 3.0]})
    mk = lambda scale: ST.Mats("root", build=lambda root, stage: (pr, np.full((3, 2), scale), np.zeros(3), ["a", "b"]))  # noqa: E731
    monkeypatch.setattr(ST.train, "fit_one", stub)
    monkeypatch.setattr(ST.panel, "data_sha", lambda root: "dsha")
    done, total, _ = ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-91",))
    assert (done, total) == (3, 3) and len(calls) == 3 and len(list(tmp_path.glob("*.npy"))) == 3 and not list(tmp_path.glob("*.tmp"))
    ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-91",))
    assert len(calls) == 3  # готовое не пересчитывается
    ST.run("root", 0, 90, 1e9, tmp_path, mk(2.0), ("H22-91",))  # MUTANT-CAUGHT: другая матрица — другой ключ
    assert len(calls) == 6
    key = ST.key_of("H22-91", "F3", 2017, 42, 0, "dsha", mk(1.0).get("H22-91")[4], ST.code_sha(), ST.cons_of("H22-91", "F3"))
    with pytest.raises(FileExistsError):
        ST.save("H22-91", {"raw": np.zeros(2), "meta": {"member": "F3", "year": 2017, "seed": 42, "b": 0, "wall_s": 1}}, key, {}, tmp_path)


def test_e_reads_both_readings_strict_and_bad_threshold():
    assert SC.e_reads(0.0100, 0.0103) == {"е_читка_BAG8": True, "е_читка_0315": True}
    assert SC.e_reads(0.0103, 0.0103) == {"е_читка_BAG8": False, "е_читка_0315": True}  # строго меньше
    assert SC.e_reads(0.0200, 0.0150) == {"е_читка_BAG8": False, "е_читка_0315": True} and SC.e_reads(0.0316, 0.0400)["е_читка_0315"] is False
    assert abs(SC.ens_bad_threshold({2020: 0.6801}) - 0.74811) < 1e-9


def test_nonfinite_guard_counts_inf_nan_and_nonpositive_and_pandas_mean_would_skip_nan():
    from models_v2.gl3v.lgbm_h22n import ens
    from models_v2.gl3v.lgbm_h22r import undef as UN
    assert UN.nonfinite(np.array([1.0, np.nan, np.inf, -1.0, 0.0, 2.0])) == 4 and UN.nonfinite(np.array([1e-300, 5.0])) == 0
    Dd = pd.DataFrame({"ticker": ["A", "A", "B", "B"], "rv": [1.0, 2.0, 1.5, 2.5]})
    good, bad = np.array([1.0, 2.0, 1.5, 2.5]), np.array([1.0, np.nan, 1.5, 2.5])
    assert np.isfinite(ens.own_m17(Dd, bad))  # MUTANT-CAUGHT: без охраны M17 с NaN-строкой молча считался бы по оставшимся строкам — охрана `nonfinite` это видит
    assert UN.nonfinite(good) == 0 and UN.nonfinite(bad) == 1
    assert np.isinf(ens.own_m17(Dd, np.array([1.0, np.inf, 1.5, 2.5]))) and UN.nonfinite(np.array([1.0, np.inf, 1.5, 2.5])) == 1


def test_undefined_stage_rows_do_not_pass_rule_and_state_why():
    from models_v2.gl3v.lgbm_h22r import undef as UN
    b = {"stage": "H22-91", "bad": {"A8": 119, "FULL": 0}, "one": pd.DataFrame({"M17_dev": [0.6, np.nan, 0.7], "плохо_2020": [1.0, np.nan, 0.0]}), "full_to_bag8": None, "full_to_ensk": None}
    rows = UN.verdict_rows(b)
    assert len(rows) == 8 and all(r["выполнено"] == "нет" for r in rows[:7]) and rows[-1]["выполнено"] == "не принята" and "119" in rows[0]["значение"]
    R = {"mats": ST.Mats("r", build=lambda root, stage: (None, np.zeros((1, 23)), None, OWN))}
    s = UN.svodka_row(R, b)
    assert s["принята"] == 0 and np.isnan(s["M17_A8"]) and s["конечных_одиночных_из_8"] == 2 and s["плохих_2020_из_8"] == 1 and s["строк_A8_не_конечных"] == 119 and s["входов"] == 23


def test_config_flags_parse_known_string_formats():
    fl = TR.model_flags(lgb.LGBMRegressor(**params(extra_trees=True, feature_fraction_bynode=0.5, linear_tree=True, linear_lambda=1e-6, monotone_constraints=[1] + [0] * 5)).fit(*synth(6)).booster_)
    assert fl["extra_trees"] == 1 and fl["feature_fraction_bynode"] == 0.5 and fl["linear_tree"] == 1 and fl["monotone"] == 1 and abs(fl["linear_lambda"] - 1e-6) < 1e-15


R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
need_data = pytest.mark.skipif(not (R / "data/regen/features_pit_v3.parquet").exists(), reason="нет корня данных")


@need_data
def test_h22_91_matrix_is_h22_63_matrix_bitwise_and_h22_90_is_current_matrix():
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_h22s import store as S22
    mats = ST.Mats(R)
    pr, X, y, cols, msha = mats.get("H22-91")
    assert msha == S22.Mats(R).get("H22-63")[4] and X.shape[1] == 23 and pr["tp"].max() <= pd.Timestamp("2021-12-31")  # те же входы, что у H22-63 (ключ матрицы), только dev
    pr0, X0, y0, cols0 = panel.build_matrix(R)
    assert mats.get("H22-90")[3] == cols0 and np.array_equal(mats.get("H22-90")[1], X0) and X0.shape[1] == 234


def test_cards_registry_matches_files():
    if not (known.DOC / "REGISTR.md").exists():
        pytest.skip("нет REGISTR.md")
    assert [b for b in known.cards_bad() if "старше регистрации" not in b] == []
