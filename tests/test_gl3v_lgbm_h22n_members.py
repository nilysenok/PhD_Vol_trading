"""Лист В10-H22M5: члены ансамбля на синтетической панели (tmp, без данных проекта): PIT-границы обучения, прореживание без утечки, bagging по датам,
известный ответ F3 на уровне шага, состав отличий от F3 по карточкам, повторяемость. Число деревьев в тестах — 60 (фикстура `fast`), боевое — 1471. Мутанты печатают MUTANT-CAUGHT.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_h22n import members as M
from models_v2.gl3v.t3 import core, eng
from models_v2.gl3v.t3c3 import fit as f3

Y, NF = 2019, 40  # 40 признаков: при colsample 0,9836 LightGBM исключает один признак на дерево (при 12 округление даёт все)


def make_panel(n_t: int = 3, seed: int = 0) -> tuple:
    """(pr, X, y): n_t бумаг, рабочие дни 2014-01-01 … 2021-12-30, tp = дата на 22 сессии позже; последние 22 строки бумаги без цели; NF признаков."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", "2021-12-30")
    parts = []
    for i in range(n_t):
        z = np.cumsum(rng.normal(0, 0.1, len(dates)))
        f = np.column_stack([z, np.roll(z, 5), np.abs(z), z * rng.normal(1, 0.1, len(dates)), np.arange(len(dates)) % 7] + [rng.normal(size=len(dates)) for _ in range(NF - 5)])
        ln = -8 + 0.8 * np.roll(z, -22) + 0.3 * rng.normal(size=len(dates))
        d = pd.DataFrame(f, columns=[f"f{k}" for k in range(NF)])
        d["date"], d["ticker"], d["tp"], d["y"] = dates, f"T{i}", pd.Series(dates).shift(-22).to_numpy(), np.exp(ln)
        parts.append(d.iloc[:-22])
    pr = pd.concat(parts, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)
    X = pr[[f"f{k}" for k in range(NF)]].to_numpy(float)
    return pr, X, np.log(pr["y"].to_numpy() + core.EPS)


@pytest.fixture(scope="module")
def world():
    return make_panel()


@pytest.fixture
def fast(monkeypatch):
    """60 деревьев вместо 1471 для скорости тестов (обе стороны сравнений читают одну и ту же спецификацию)."""
    orig = f3.noes_spec
    monkeypatch.setattr(f3, "noes_spec", lambda: {**orig(), "ntrees": [60]})


def test_pit_window_rejects_year_y_minus_1_in_training(world):
    pr, _, _ = world
    fit, _, test, _ = eng.make_split(pr, Y, f3.noes_spec())
    M.check_window(pr, fit, test, Y)  # правильное обучение проходит
    assert pr.loc[fit, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31)
    bad = pr.index[pr["tp"] <= pd.Timestamp(Y - 1, 12, 31)].to_numpy()  # мутант: год Y−1 в обучении
    with pytest.raises(ValueError):
        M.check_window(pr, bad, test, Y)
    print("MUTANT-CAUGHT: год Y−1 в обучении")


def test_fit_step_refuses_mutated_split(world, monkeypatch, fast):
    pr, X, y = world
    real = eng.make_split

    def leaky(p, year, spec):
        fit, es, test, ref = real(p, year, spec)
        return p.index[p["tp"] <= pd.Timestamp(year - 1, 12, 31)].to_numpy(), es, test, ref
    monkeypatch.setattr(M.eng, "make_split", leaky)
    with pytest.raises(ValueError):
        M.fit_step("F3k", pr, X, y, Y, 42)
    print("MUTANT-CAUGHT: fit_step с обучением до 31.12.(Y−1)")


def test_thinning_disjoint_union_subset_and_past_only(world):
    pr, _, _ = world
    fit, _, _, _ = eng.make_split(pr, Y, f3.noes_spec())
    cl = M.thin_classes(pr, fit)
    assert len(cl) == 5 and sum(len(c) for c in cl) == len(fit)
    assert np.array_equal(np.sort(np.concatenate(cl)), np.sort(fit)) and not any(np.intersect1d(cl[a], cl[b]).size for a in range(5) for b in range(a + 1, 5))
    assert all(pr.loc[c, "tp"].max() <= pd.Timestamp(Y - 2, 12, 31) for c in cl), "прореженный набор вышел за обучающее окно F3"
    codes = M.date_codes(pr)
    for j, c in enumerate(cl):
        assert (codes[c] % 5 == j).all()
        assert (np.diff(np.unique(codes[c])) == 5).all(), "шаг между датами подмодели не равен 5 сессиям"
    cut = pr["date"] <= pd.Timestamp("2018-06-30")  # номер даты зависит только от дат до неё
    assert np.array_equal(M.date_codes(pr[cut]), codes[cut.to_numpy()])


def test_thinning_classes_are_nested_across_steps(world):
    """Класс вычетов прошлого шага — часть класса следующего (одна нумерация дат на все шаги)."""
    pr, _, _ = world
    fit, _, _, _ = eng.make_split(pr, Y, f3.noes_spec())
    fit2, _, _, _ = eng.make_split(pr, Y + 1, f3.noes_spec())
    for j in range(5):
        assert set(M.thin_classes(pr, fit)[j]) <= set(M.thin_classes(pr, fit2)[j])


def all_or_none(inv: np.ndarray, h: np.ndarray) -> bool:
    return all(len(np.unique(h[inv == k])) == 1 for k in range(int(inv.max()) + 1))


def test_date_bagging_is_by_date_and_zeroes_grad_hess(world):
    pr, _, y = world
    inv = np.unique(M.date_codes(pr), return_inverse=True)[1]
    obj = M.date_bag_objective(inv, M.BAG_FRAC, 42)
    pred, fr = np.zeros(len(y)), []
    for _ in range(30):
        g, h = obj(y, pred)
        assert all_or_none(inv, h) and set(np.unique(h)) <= {0.0, 1.0}
        assert (g[h == 0] == 0).all() and np.allclose(g[h == 1], (pred - y)[h == 1])
        fr.append(h.mean())
    assert abs(np.mean(fr) - M.BAG_FRAC) < 0.05 and obj.state["k"] == 30
    assert not np.array_equal(M.date_mask(100, 0.6, 42, 0), M.date_mask(100, 0.6, 42, 1))
    assert np.array_equal(M.date_mask(100, 0.6, 42, 3), M.date_mask(100, 0.6, 42, 3))
    assert not np.array_equal(M.date_mask(100, 0.6, 42, 3), M.date_mask(100, 0.6, 43, 3))
    row_mutant = (np.random.default_rng(1).random(len(y)) < M.BAG_FRAC).astype(float)  # мутант: bagging по строкам
    assert not all_or_none(inv, row_mutant)
    print("MUTANT-CAUGHT: bagging по строкам вместо дат")


def test_date_bag_with_all_dates_equals_plain_l2():
    import lightgbm as lgb
    pr, X, y = make_panel(2, 5)
    sub = pr.index[pr["date"] < "2016-01-01"].to_numpy()
    inv = np.unique(M.date_codes(pr)[sub], return_inverse=True)[1]
    base = dict(n_estimators=40, num_leaves=15, min_child_samples=20, learning_rate=0.1, verbosity=-1, random_state=1, n_jobs=1, deterministic=True, force_row_wise=True)
    a = lgb.LGBMRegressor(**base).fit(X[sub], y[sub]).predict(X[sub])
    init = float(y[sub].mean())
    m = lgb.LGBMRegressor(**base, objective=M.date_bag_objective(inv, 1.0, 1)).fit(X[sub], y[sub], init_score=np.full(len(sub), init))
    assert np.allclose(m.predict(X[sub]) + init, a, rtol=0, atol=1e-8)


def test_known_answer_f3_pass_equals_closed_fit(world, fast):
    pr, X, y = world
    mine = M.fit_step("F3k", pr, X, y, Y, 42)["test"]
    ref = f3.fit_noes(pr, X, y, Y, f3.noes_spec(), 42)["test"]
    assert np.array_equal(mine["f"].to_numpy(), ref["f"].to_numpy()) and mine[["date", "ticker"]].equals(ref[["date", "ticker"]])


def test_members_differ_from_f3_only_by_card_parameters():
    base = M.params("F3k", 42, Y)
    want = {"H29": {"linear_tree", "linear_lambda"}, "H30": {"extra_trees", "colsample_bytree"}, "H31": set()}
    for mem, keys in want.items():
        p = M.params(mem, 42, Y)
        assert {k for k in set(p) | set(base) if p.get(k) != base.get(k)} == keys, mem
    assert M.params("H29", 42, Y)["linear_tree"] is True and M.params("H29", 42, Y)["n_jobs"] == 1 and M.params("H29", 42, Y)["linear_lambda"] == 0.0
    assert M.params("H30", 42, Y)["colsample_bytree"] == 0.3 and M.params("H30", 42, Y)["extra_trees"] is True and M.params("H30", 42, Y)["n_jobs"] == 1
    assert base["n_estimators"] == 1471 and base["n_jobs"] == 1 and M.BAG_FRAC == base["subsample"] and M.THIN == 5


@pytest.mark.parametrize("mem,n_models", [("H29", 1), ("H30", 1), ("H31", 5)])
def test_members_train_finite_and_repeat(world, fast, mem, n_models):
    pr, X, y = world
    a, b = M.fit_step(mem, pr, X, y, Y, 42), M.fit_step(mem, pr, X, y, Y, 42)
    assert a["meta"]["n_models"] == n_models and len(a["meta"]["n_trees"]) == n_models and a["meta"]["n_nonfinite"] == 0
    assert np.isfinite(a["test"]["f"]).all() and (a["test"]["f"] > 0).all() and len(a["test"]) == a["meta"]["n_test"]
    assert np.array_equal(a["test"]["f"].to_numpy(), b["test"]["f"].to_numpy()), "ряд не повторяется побитно при тех же параметрах"
    assert a["meta"]["max_tp_fit"] <= f"{Y - 2}-12-31"
    c = M.fit_step(mem, pr, X, y, Y, 43)
    assert not np.array_equal(a["test"]["f"].to_numpy(), c["test"]["f"].to_numpy())  # зерно меняет ряд


def test_future_targets_do_not_change_forecast(world, fast):
    """Цели пар с t⁺ после 31.12.(Y−2) и тест не входят в обучение: их порча не меняет прогноз."""
    pr, X, y = world
    late = (pr["tp"] > pd.Timestamp(Y - 2, 12, 31)).to_numpy()
    y2 = y.copy()
    y2[late] += 3.0
    for mem in ("F3k", "H31"):
        a = M.fit_step(mem, pr, X, y, Y, 42)["test"]["f"].to_numpy()
        b = M.fit_step(mem, pr, X, y2, Y, 42)["test"]["f"].to_numpy()
        assert np.array_equal(a, b), mem
