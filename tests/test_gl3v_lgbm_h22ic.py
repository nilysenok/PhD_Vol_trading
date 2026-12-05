"""Тесты листа В20-IC (H22-71, H22-72). Синтетика — всегда (настоящая LightGBM на малых данных, один поток). Мутанты — подмена: инвариант обязан упасть (`MUTANT-CAUGHT`).
Главное: ограничение взаимодействий действительно соблюдается в обученной модели (разбор дампа: ни одно дерево не смешивает группы), мутант «ограничение не передано» ловится, монотонность — на сетке.
В сеть тесты не ходят; окно после 2021 не читается; настоящие ряды обучения не нужны.
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.lgbm_h22bag import define as DB
from models_v2.gl3v.lgbm_h22ic import define as D, known, store as ST, train as TR
from models_v2.gl3v.lgbm_h22s import score as SS
from models_v2.gl3v.t3c7 import fit as f7

COLS = data.feature_names("diss")
N = len(COLS)
OWN = [i for i, c in enumerate(COLS) if c in data.OWN_FEATURES]
EXT = [i for i in range(N) if i not in OWN]
MON14_IDX = [COLS.index(c) for c in D.MON14]


def synth(n=1200, seed=0, kind="mix"):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, N))
    if kind == "mix":  # взаимодействие собственного и внешнего: свободное дерево его использует
        y = X[:, OWN[0]] * X[:, EXT[0]] + X[:, OWN[1]] + X[:, EXT[1]] + rng.normal(0, 0.1, n)
    else:  # немонотонная зависимость от каждого из 14 столбцов монотонности
        y = sum(np.sin(2.5 * X[:, i]) for i in MON14_IDX[:4]) + rng.normal(0, 0.1, n)
    return X, y


def params(**over):
    return {"n_estimators": 25, "num_leaves": 15, "random_state": 1, "n_jobs": 1, "verbosity": -1, "deterministic": True, "force_row_wise": True, **over}


def test_groups_cover_all_columns_without_overlap_and_mutants_refused():
    g = D.groups(COLS)
    assert len(g[0]) == 23 and len(g[1]) == 211 and sorted(g[0] + g[1]) == list(range(234)) and set(g[0]).isdisjoint(g[1])
    assert all(COLS[i] in data.OWN_FEATURES for i in g[0]) and not any(COLS[i] in data.OWN_FEATURES for i in g[1])
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: пересечение групп
        D.check_groups([g[0] + [g[1][0]], g[1]], N)
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: столбец вне групп
        D.check_groups([g[0], g[1][:-1]], N)


def test_mon14_and_rand7_lists():
    assert len(D.MON14) == 14 and len(set(D.MON14)) == 14 and set(D.MON14[:7]) == set(f7.MONO) and set(D.MON14) <= set(data.OWN_FEATURES)
    assert sum(D.mono_vector(D.MON14, COLS)) == 14 and sum(D.mono_vector(tuple(f7.MONO), COLS)) == 7 == sum(f7.mono_vector(COLS))
    assert D.mono_vector(tuple(f7.MONO), COLS) == f7.mono_vector(COLS)  # 7 действующих — тот же вектор, что у MON
    assert len(D.RAND7) == 7 and set(D.RAND7) & set(data.OWN_FEATURES) == set() and set(D.RAND7) <= set(COLS)
    with pytest.raises(ValueError):  # MUTANT-CAUGHT: нет столбца — отказ, а не молчаливый пропуск
        D.mono_vector(D.MON14 + ("нет_такого",), COLS)
    assert {"rv", "rv_annualized", "rsv_pos", "rsv_neg", "bv", "bv_annualized"} == set(D.EVENING) and set(D.EVENING) <= set(D.MON14)


def tree_mixed(model, groups):
    return TR.mixed_trees(model.booster_, groups)["mixed"]


def test_interaction_constraints_hold_in_trained_model_by_dump_and_mutant_caught():
    X, y = synth()
    g = D.groups(COLS)
    ic = lgb.LGBMRegressor(**params(interaction_constraints=g)).fit(X, y)
    free = lgb.LGBMRegressor(**params()).fit(X, y)  # MUTANT: ограничение не передано
    d_ic = TR.mixed_trees(ic.booster_, g)
    assert d_ic["mixed"] == 0 and d_ic["trees"] == 25 and d_ic["per_group"][0] > 0 and d_ic["per_group"][1] > 0  # обе группы используются, смешения нет
    assert tree_mixed(free, g) > 0  # MUTANT-CAUGHT: без ограничения деревья смешивают группы — разбор дампа это видит
    assert not np.allclose(ic.predict(X[:50]), free.predict(X[:50]))  # ограничение действительно меняет модель


def test_single_group_equals_unconstrained_bitwise():
    X, y = synth(seed=3)
    a = lgb.LGBMRegressor(**params(interaction_constraints=[list(range(N))])).fit(X, y).predict(X)
    b = lgb.LGBMRegressor(**params()).fit(X, y).predict(X)
    assert np.array_equal(a, b)  # известный ответ: «одна группа на все признаки» = без ограничения


def test_tree_features_walks_all_splits():
    leaf = {"leaf_value": 1.0}
    tree = {"split_feature": 3, "left_child": {"split_feature": 7, "left_child": leaf, "right_child": leaf}, "right_child": {"split_feature": 3, "left_child": leaf, "right_child": leaf}}
    assert TR.tree_features(tree) == {3, 7} and TR.tree_features(leaf) == set()


def fake_fit_model(pr, X, y, cols, Y, seed, drop=None, mono=False, **over):
    """Заглушка `probe.fit_model`: настоящая LightGBM на малых данных, параметры ограничений — ровно те, что передал код ступени."""
    n = len(X) // 2
    p = params(random_state=seed, **({"monotone_constraints": f7.mono_vector(cols)} if mono else {}))
    p.update(over)
    m = lgb.LGBMRegressor(**p).fit(X[:n], y[:n])
    return {"m": m, "use": np.arange(n), "test": np.arange(n, len(X)), "raw": m.predict(X[n:]), "n_trees": int(m.booster_.num_trees()), "wall_s": 0.0}


def fit_env(monkeypatch, n=1200):
    pr = pd.DataFrame({"date": pd.bdate_range("2016-01-01", periods=n), "tp": pd.bdate_range("2016-02-01", periods=n)})
    monkeypatch.setattr(TR.P, "fit_model", fake_fit_model)
    monkeypatch.setattr(TR.P, "split", lambda pr_, Y: (np.arange(n // 2), np.array([], int), np.arange(n // 2, n)))
    monkeypatch.setattr(TR.DB, "check_use", lambda *a, **k: None)
    return pr


def test_fit_one_passes_constraints_for_both_members_and_mutant_caught(monkeypatch):
    pr = fit_env(monkeypatch)
    X, y = synth()
    for member in ("F3", "MON"):
        m = TR.fit_one("H22-71", member, pr, X, y, COLS, 2017, 42, 0)["meta"]
        assert m["trees_mixed"] == 0 and m["trees_own"] > 0 and m["trees_ext"] > 0 and m["n_inputs"] == 234, member
        m72 = TR.fit_one("H22-72", member, pr, X, y, COLS, 2017, 42, 0)["meta"]
        assert m72["trees_mixed"] > 0, member  # у H22-72 ограничения взаимодействий нет: деревья смешивают группы (описательно)
    monkeypatch.setattr(D, "fit_args", lambda stage, member, cols: (member == "MON", {}))  # MUTANT: ограничение не передано
    assert TR.fit_one("H22-71", "F3", pr, X, y, COLS, 2017, 42, 0)["meta"]["trees_mixed"] > 0  # MUTANT-CAUGHT
    with pytest.raises(ValueError):
        TR.fit_one("H22-71K", "MON", pr, X, y, COLS, 2017, 42, 1)  # у контроля H22-71K только F3
    with pytest.raises(ValueError):
        TR.fit_one("H22-71K", "F3", pr, X, y, COLS, 2017, 42, 0)  # у контроля только b = 1


def test_fit_args_per_stage_and_member():
    assert D.fit_args("H22-71", "F3", COLS) == (False, {"interaction_constraints": D.groups(COLS)})
    assert D.fit_args("H22-71", "MON", COLS) == (True, {"interaction_constraints": D.groups(COLS)})  # MON сохраняет свои 7 монотонных
    assert D.fit_args("H22-72", "F3", COLS) == (False, {})  # F3 прежний
    mono, over = D.fit_args("H22-72", "MON", COLS)
    assert mono is False and over["monotone_constraints"] == D.mono_vector(D.MON14, COLS) and "interaction_constraints" not in over
    assert sum(D.fit_args("H22-72K", "MON", COLS)[1]["monotone_constraints"]) == 14 and D.fit_args("H22-71K", "F3", COLS)[1] == {"interaction_constraints": D.groups(COLS)}
    with pytest.raises(ValueError):
        D.fit_args("H22-99", "F3", COLS)


def grid_violations(model, idx, rng, n_base=40, n_grid=30):
    """Сколько (строка, столбец) на сетке нарушают неубывание прогноза по столбцу idx (возрастание значения при прочих неизменных)."""
    base = rng.normal(size=(n_base, N))
    grid = np.linspace(-3, 3, n_grid)
    bad = 0
    for j in idx:
        for r in base:
            Z = np.tile(r, (n_grid, 1))
            Z[:, j] = grid
            bad += int((np.diff(model.predict(Z)) < -1e-9).any())
    return bad


def test_monotonicity_on_grid_for_14_columns_and_mutant_caught():
    X, y = synth(kind="sin")
    mono = D.mono_vector(D.MON14, COLS)
    c = lgb.LGBMRegressor(**params(monotone_constraints=mono)).fit(X, y)
    free = lgb.LGBMRegressor(**params()).fit(X, y)  # MUTANT: ограничение не передано
    assert grid_violations(c, MON14_IDX, np.random.default_rng(5)) == 0  # на сетке — ни одного нарушения по всем 14 столбцам
    assert grid_violations(free, MON14_IDX[:4], np.random.default_rng(5)) > 0  # MUTANT-CAUGHT: без ограничения нарушения есть
    mono7 = lgb.LGBMRegressor(**params(monotone_constraints=D.mono_vector(tuple(f7.MONO), COLS))).fit(X, y)
    new7 = [COLS.index(c_) for c_ in D.MON14_EXTRA]
    assert grid_violations(mono7, new7[:3], np.random.default_rng(6)) >= 0  # справочно: 7 действующих новых столбцов не ограничивают


def test_shift_external_changes_only_external_block_by_whole_dates():
    k, n_dates, per = 5, 12, 3
    dates = np.repeat(pd.bdate_range("2016-01-01", periods=n_dates).to_numpy("datetime64[ns]"), per)
    cols = ["rv", "rsv_pos", "ext_a", "ext_b"]
    base = np.arange(n_dates, dtype=float)[:, None] * np.array([[0.0, 0.0, 1.0, 10.0]]) + np.array([[1.0, 2.0, 0.0, 0.0]])
    X = np.repeat(base, per, axis=0)
    X[:, 0] += np.tile(np.arange(per), n_dates)  # собственный признак различается у бумаг даты
    Y = D.shift_external(X, dates, cols, k)
    assert np.array_equal(Y[:, :2], X[:, :2])  # собственные не тронуты
    got = Y[::per, 2]
    assert np.array_equal(got, np.roll(base[:, 2], k)) and got[k] == base[0, 2] and got[0] == base[n_dates - k, 2]  # циклически: значение даты i — от даты i − k
    assert all(len(set(Y[i * per:(i + 1) * per, 3])) == 1 for i in range(n_dates))  # у бумаг одной даты внешнее значение одно
    assert not np.array_equal(D.shift_external(X, dates, cols, 0)[:, 2], Y[:, 2]) and np.array_equal(D.shift_external(X, dates, cols, 0), X)  # MUTANT-CAUGHT: сдвиг 0 не меняет матрицу, сдвиг k — меняет
    assert D.shifted("H22-71K") and not D.shifted("H22-71") and not D.shifted("H22-72K")


def test_jobs_total_unique_and_control_sets():
    j = ST.jobs()
    assert len(j) == ST.TOTAL == 540 and len(set(j)) == 540 and ST.PER_STAGE == 270
    assert {b for *_, b in j} == set(range(9)) and {st for st, *_ in j} == set(D.STAGES) and {m for _, m, *_ in j} == {"F3", "MON"} and {s for *_, s, _ in j} == set(DB.SEEDS)
    c = ST.jobs(D.CONTROLS)
    assert len(c) == 30 and {b for *_, b in c} == {1} and {(st, m) for st, m, *_ in c} == {("H22-71K", "F3"), ("H22-72K", "MON")} and ST.PER_CONTROL == 15
    assert ST.train.fit_one.__module__.endswith("lgbm_h22ic.train") and DB.FRAC == 0.02 and DB.gen_seed(8, 44) == 8044


def test_cache_key_depends_on_every_input_including_constraints():
    cons = ST.cons_of("H22-71", "F3", COLS)
    k0 = ST.key_of("H22-71", "F3", 2020, 42, 3, "d", "m", "c", cons)
    assert k0 == ST.key_of("H22-71", "F3", 2020, 42, 3, "d", "m", "c", cons)
    variants = [("H22-72", "F3", 2020, 42, 3, "d", "m", "c", cons), ("H22-71", "MON", 2020, 42, 3, "d", "m", "c", cons), ("H22-71", "F3", 2021, 42, 3, "d", "m", "c", cons),
                ("H22-71", "F3", 2020, 43, 3, "d", "m", "c", cons), ("H22-71", "F3", 2020, 42, 4, "d", "m", "c", cons), ("H22-71", "F3", 2020, 42, 3, "d2", "m", "c", cons),
                ("H22-71", "F3", 2020, 42, 3, "d", "m2", "c", cons), ("H22-71", "F3", 2020, 42, 3, "d", "m", "c2", cons), ("H22-71", "F3", 2020, 42, 3, "d", "m", "c", ST.cons_of("H22-72", "F3", COLS))]
    assert len({k0, *[ST.key_of(*v) for v in variants]}) == 10  # подмена любого входа, в том числе ограничения, — промах кэша
    assert len({ST.cons_of("H22-71", "F3", COLS), ST.cons_of("H22-71", "MON", COLS), ST.cons_of("H22-72", "F3", COLS), ST.cons_of("H22-72", "MON", COLS), ST.cons_of("H22-72K", "MON", COLS)}) == 5


def test_store_run_resumes_atomic_no_overwrite_and_matrix_change_misses(tmp_path, monkeypatch):
    calls = []

    def stub(stage, member, pr, X, y, cols, Y, seed, b, cut=None):
        calls.append((stage, member, Y, seed, b))
        return {"raw": np.full(5, float(b)), "meta": {"member": member, "year": Y, "seed": seed, "b": b, "wall_s": 0.1, "max_tp_fit": "2015-12-30", "max_date_test": "2017-12-29"}}

    pr = pd.DataFrame({"ticker": ["A"] * 3, "date": pd.to_datetime(["2016-01-04", "2016-01-05", "2016-01-06"]), "y": [1.0, 2.0, 3.0]})
    mk = lambda scale: ST.Mats("root", build=lambda root: (pr, np.full((3, 2), scale), np.zeros(3), ["a", "b"]))  # noqa: E731
    monkeypatch.setattr(ST.train, "fit_one", stub)
    monkeypatch.setattr(ST.panel, "data_sha", lambda root: "dsha")
    done, total, _ = ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-71",))  # 3 из 270 заданий ступени достаются процессу 0 из 90
    assert (done, total) == (3, 3) and len(calls) == 3 and len(list(tmp_path.glob("*.npy"))) == 3 and not list(tmp_path.glob("*.tmp"))
    ST.run("root", 0, 90, 1e9, tmp_path, mk(1.0), ("H22-71",))
    assert len(calls) == 3  # готовое не пересчитывается
    ST.run("root", 0, 90, 1e9, tmp_path, mk(2.0), ("H22-71",))  # MUTANT-CAUGHT: другая матрица — другой ключ, обучение заново
    assert len(calls) == 6 and len(list(tmp_path.glob("*.npy"))) == 6
    key = ST.key_of("H22-71", "F3", 2017, 42, 0, "dsha", mk(1.0).get("H22-71")[4], ST.code_sha(), ST.cons_of("H22-71", "F3", ["a", "b"]))
    with pytest.raises(FileExistsError):
        ST.save("H22-71", {"raw": np.zeros(2), "meta": {"member": "F3", "year": 2017, "seed": 42, "b": 0, "wall_s": 1}}, key, {}, tmp_path)


def test_shifted_control_matrix_differs_and_other_stages_share_base():
    pr = pd.DataFrame({"ticker": ["A", "B"] * 300, "date": np.repeat(pd.bdate_range("2016-01-01", periods=300), 2)})
    cols = ["rv", "ext_a"]
    X = np.repeat(np.arange(300, dtype=float), 2)[:, None] * np.array([[0.0, 1.0]]) + np.array([[1.0, 0.0]])
    calls = []
    mats = ST.Mats("r", build=lambda root: (calls.append(1) or (pr, X, np.zeros(600), cols)))
    a, b, c = mats.get("H22-71"), mats.get("H22-72"), mats.get("H22-71K")
    assert len(calls) == 1 and a[4] == b[4] and np.array_equal(a[1], X)  # базовая матрица строится один раз
    ext = [i for i, col in enumerate(cols) if col not in data.OWN_FEATURES]
    assert ext == [1] and c[4] != a[4] and not np.array_equal(c[1][:, 1], X[:, 1]) and np.array_equal(c[1][:, 0], X[:, 0])


def test_rule_a_to_zh_each_condition_flips_and_e_is_strict():
    mm = lambda **k: {"gain_pct": 2.0, "years_better": 4, "worst_year_pct": -1.0, "tickers_better": 12, "dm_nw_p1": 0.03, "seeds_all_better": True, **k}  # noqa: E731
    assert all(SS.rule(mm(), 0.010, 0.012, 0.5).values())
    for k, m in {"а": mm(gain_pct=0.99), "б": mm(years_better=2), "в": mm(tickers_better=9), "г": mm(dm_nw_p1=0.10), "д": mm(seeds_all_better=False)}.items():
        r = SS.rule(m, 0.010, 0.012, 0.5)
        assert not r[k] and sum(r.values()) == 6, k
    assert not SS.rule(mm(), 0.0103, 0.0103, 0.5)["е"] and SS.rule(mm(), 0.0100, 0.0103, 0.5)["е"] and not SS.rule(mm(), 0.0100, 0.0103, -0.1)["ж"]
    assert not SS.rule(mm(), 0.0200, 0.0150, 0.5)["е"]  # равное с равным: BAG на b = 1…8 уже уже, чем 0,0315 — размах 0,020 не проходит


R = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")
need_data = pytest.mark.skipif(not (R / "data/regen/features_pit_v3.parquet").exists(), reason="нет корня данных")


@need_data
def test_scoring_pipeline_on_bag_rows_gives_zero_effect_known_answer(tmp_path):
    """Известный ответ конвейера счёта: ступень, заполненная рядами H22-60 (b = 0 берёт b = 1), даёт A8 = BAG8 — эффект 0, правило (а)–(ж) не выполнено, размах = размах первых 8 одиночных BAG."""
    from models_v2.gl3v.lgbm_h22bag import store as BS
    from models_v2.gl3v.lgbm_h22ic import outputs as O
    from models_v2.gl3v.lgbm_h22n import panel
    mats, dsha, code = ST.Mats(R), panel.data_sha(R), ST.code_sha()
    cols, msha = mats.get("H22-71")[3], mats.get("H22-71")[4]
    bcode = BS.code_sha()
    for (st, m, Y, s, b) in ST.jobs(("H22-71",)):
        raw = np.load(BS.path_of(m, Y, s, max(b, 1), BS.key_of(m, Y, s, max(b, 1), dsha, bcode), "npy"))
        ST.save(st, {"raw": raw, "meta": {"member": m, "year": Y, "seed": s, "b": b, "wall_s": 0.0}}, ST.key_of(st, m, Y, s, b, dsha, msha, code, ST.cons_of(st, m, cols)), {}, tmp_path)
    res = O.compute(R, mats, ["H22-71"], tmp_path)
    blk, rng8 = res["blocks"]["H22-71"], float(res["bag8"]["M17_dev"].max() - res["bag8"]["M17_dev"].min())
    assert abs(blk["m"]["gain_pct"]) < 1e-9 and blk["rule"]["а"] is False and not all(blk["rule"].values()) and abs(blk["range"] - rng8) < 1e-12 and abs(blk["no2020"]) < 1e-9
    assert abs(float(res["bag8"]["M17_dev"].min()) - float(blk["one"]["M17_dev"].min())) < 1e-12
    from models_v2.gl3v.lgbm_h22s import outputs as OS
    tb, sv, vd, ta = OS.table_b(res), OS.svodka(res), OS.verdict_rows(res), OS.table_a(res)  # таблицы строятся без ошибок на рядах этой ступени
    assert len(sv) == 1 and sv["входов"].iloc[0] == 234 and len(vd) == 8 and sv["принята"].iloc[0] == 0 and len(ta) == 16 + 8 and abs(sv["эффект_к_BAG8_%"].iloc[0]) < 1e-9
    assert "H22-71 усреднённая по 8" in set(tb["ряд"])


def test_cards_registry_matches_files():
    if not (known.DOC / "REGISTR.md").exists():
        pytest.skip("нет REGISTR.md")
    assert [b for b in known.cards_bad() if "старше регистрации" not in b] == []
