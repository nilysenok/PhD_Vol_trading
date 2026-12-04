"""xgbtik T12_13_a в форме T2c35: дополнительные тесты по замечаниям независимой проверки (VERIFY_TIK_T13.md, п. 7: мутанты M09, M12, M15).

M12 — общий выбор точки: среднее по бумагам (а не медиана), 5 бумаг, где среднее и медиана дают разные точки (`st6_pick.pick_multi`, `st2_cell.pick_common`).
M15 — заглушка опоры (среднее ln RV при x ≤ 0 / пропуске / нехватке строк) считается только по обучающим строкам ячейки: подмена целей прогнозного года
не меняет ни заглушку, ни прогноз. M09 — итоговая модель имеет ровно выбранное n деревьев (число раундов бустера, независимый пересчёт, отличие от 2000).
У каждого — мутант (копия пакета с одной заменой; фрагмент не найден — тест падает): настоящий код проходит проверку, мутант обязан её провалить.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st7_cell as M
import xgboost as xgb

from models_v2.gl3v.xgbtik import consts
from models_v2.gl3v.xgbtik import st2_cell as P2
from models_v2.gl3v.xgbtik import st6_pick as P6
from models_v2.gl3v.xgbtik import st7_har as R

EPS, Y, HOR = consts.EPS, 2018, 5
KEYS = [(0, 500), (0, 750), (1, 500)]
# (значения QLIKE точек по пяти бумагам, ожидаемая точка по среднему, точка по медиане — её выбрал бы мутант)
PICK_CASES = [
    ({(0, 500): [1, 1, 1, 1, 9], (0, 750): [1.8] * 5, (1, 500): [3] * 5}, (0, 750), (0, 500)),   # среднее 2,6 / 1,8 / 3; медиана 1 / 1,8 / 3
    ({(0, 500): [3, 3, 3, 0.1, 0.1], (0, 750): [2] * 5, (1, 500): [4] * 5}, (0, 500), (0, 750)),  # среднее 1,84 / 2 / 4; медиана 3 / 2 / 4
]
TICKS = ("T1", "T2", "T3", "T4", "T5")


def curves(vals: dict) -> dict:
    return {t: [[i, n, float(vals[(i, n)][k])] for (i, n) in KEYS] for k, t in enumerate(TICKS)}


def check_pick(pick, case, multi: bool) -> None:
    """multi — pick_multi (по годам 2017–2019 с теми же кривыми), иначе pick_common (один набор кривых)."""
    vals, by_mean, by_median = case
    exp_mean = {k: float(np.mean(v)) for k, v in vals.items()}
    assert min(exp_mean, key=exp_mean.get) == by_mean and by_mean != by_median  # данные различают среднее и медиану
    cur = curves(vals)
    got = pick({y: {"curves": cur, "n_val": 1} for y in (2017, 2018, 2019)}) if multi else pick(cur)
    assert got[:2] == by_mean and got[2] == pytest.approx(exp_mean[by_mean], rel=1e-12)


@pytest.mark.parametrize("case", PICK_CASES)
def test_m12_pick_multi_and_common_use_mean_over_tickers(case):
    check_pick(P6.pick_multi, case, True)
    check_pick(P2.pick_common, case, False)


@pytest.mark.parametrize("fname,mod,name,multi,old,new", [
    ("st6_pick.py", "st6_pick", "pick_multi", True, "means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])",
     "means.append([float(np.median([m[k] for m in maps.values()])) for k in ks])"),
    ("st2_cell.py", "st2_cell", "pick_common", False, "mean = {k: float(np.mean([m[k] for m in maps.values()])) for k in keys}",
     "mean = {k: float(np.median([m[k] for m in maps.values()])) for k in keys}")])
def test_m12_mutant_median_is_caught(tmp_path, fname, mod, name, multi, old, new):
    pick = getattr(H.mod(H.mutant(tmp_path, fname, old, new), mod), name)
    caught = 0
    for case in PICK_CASES:
        try:
            check_pick(pick, case, multi)
        except AssertionError:
            caught += 1
    assert caught == len(PICK_CASES)  # мутант (медиана по бумагам) ошибается в обоих случаях


def jan(y):
    return M.jan(y)


def dirty_year(d):
    """Прогнозный год: x = 0, пропуск, x < 0 в разных признаках (опора этих строк — заглушка)."""
    idx = d.index[(d["date"] >= jan(Y)) & (d["date"] < jan(Y + 1))]
    d.loc[idx[::5], "rv_d"] = 0.0
    d.loc[idx[2::7], "rv_w"] = np.nan
    d.loc[idx[3::11], "rv_m"] = -1.0
    return d


def swap_forecast_targets(df, k=float(np.exp(4.0))):
    """Цели строк с датой прогноза ≥ 1 января Y умножены на e⁴ (ln RV +4): обучающие строки не затронуты."""
    out = df.copy()
    late = out["date"] >= jan(Y)
    for h in (1, 5, 22):
        out.loc[late, f"y{h}"] = out.loc[late, f"y{h}"] * k
    return out


def train_means(df, ticker="BBB", h=HOR):
    """Независимо: среднее ln RV строк с t⁺ < 1.01.Y (итог), с t⁺ < 1.01.(Y−1) (настройка), по всем строкам бумаги."""
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()]
    y, tp = np.log(d[f"y{h}"].to_numpy() + EPS), d[f"tp{h}"]
    return float(y[(tp < jan(Y)).to_numpy()].mean()), float(y[(tp < jan(Y - 1)).to_numpy()].mean()), float(y.mean())


def check_fallback_bad_rows(cm) -> None:
    a = M.spanel(post=dirty_year, noise=0.2, drift=0.3, seed=4)
    b = swap_forecast_targets(a)
    fb_final, fb_tune, all_b = train_means(a)
    assert train_means(b)[:2] == (fb_final, fb_tune) and abs(fb_final - all_b) > 0.3  # обучение не тронуто, «все строки» — иное число
    rows = a[(a["ticker"] == "BBB") & (a["date"] >= jan(Y)) & (a["date"] < jan(Y + 1))]
    bad = ~R.usable(rows)
    assert bad.sum() >= 20
    for fn in (M.zero, M.tune, M.common):
        (oa, ma, ra), (ob, mb, rb) = fn(a, cellmod=cm), fn(b, cellmod=cm)
        for meta in (ma, mb):
            assert meta["fallback_final"] == pytest.approx(fb_final, abs=1e-12) and meta["fallback_tune"] == pytest.approx(fb_tune, abs=1e-12)
        assert not np.allclose(oa["y"], ob["y"]) and np.array_equal(oa["yhat"], ob["yhat"])  # цели года Y сменились, прогноз — нет
        assert ma["s2_tr"] == mb["s2_tr"] and ma["s2_val"] == mb["s2_val"] and np.array_equal(ra["yhat"], rb["yhat"])
    out = M.zero(b, cellmod=cm)[0]  # у T13_0 ŷ строк с непригодным x — ровно заглушка
    assert np.allclose(out["yhat"].to_numpy()[bad], fb_final, atol=1e-12) and not np.allclose(out["yhat"].to_numpy()[~bad], fb_final, atol=1e-3)


def check_fallback_few_rows(cm) -> None:
    """Обучение настройки короче MIN_ROWS: регрессии нет, опора валидации — среднее только по этим строкам (не по всей истории и не по прогнозному году)."""
    a = M.spanel(start="2016-12-19", end="2019-12-31", noise=0.2, drift=0.3, seed=6)
    b = swap_forecast_targets(a)
    fb_final, fb_tune, all_b = train_means(a)
    d = a[(a["ticker"] == "BBB") & a["y5"].notna()]
    n_tune = int((d["tp5"] < jan(Y - 1)).sum())
    assert 0 < n_tune < R.MIN_ROWS and abs(fb_tune - all_b) > 0.1 and abs(train_means(b)[2] - fb_tune) > 0.3
    for df in (a, b):
        out, meta, res = M.zero(df, cellmod=cm)
        assert meta["har_tune"] is None and meta["har_final"] is not None
        assert meta["fallback_tune"] == pytest.approx(fb_tune, abs=1e-12) and meta["fallback_final"] == pytest.approx(fb_final, abs=1e-12)
        assert np.allclose(res["yhat"], fb_tune, atol=1e-12)  # валидация модели настройки — константа-заглушка по обучающим строкам


def test_m15_fallback_uses_training_rows_only_known_answer():
    check_fallback_bad_rows(M.C)
    check_fallback_few_rows(M.C)


def test_m15_mutant_fallback_over_all_rows_is_caught(tmp_path):
    old = "coef, fb = fit(df, y, fit_mask), float(np.mean(y[fit_mask]))"
    cm = H.mod(H.mutant(tmp_path, "st7_cell.py", old, "coef, fb = fit(df, y, fit_mask), float(np.mean(y))"), "st7_cell")
    for check in (check_fallback_bad_rows, check_fallback_few_rows):
        with pytest.raises(AssertionError):
            check(cm)


def final_with_boosters(cm, mp, n):
    """final_cell T12_13_a при n деревьях: (строки прогноза, мета, обученные бустеры по порядку: итоговая модель, модель без валидационного года)."""
    boosters, orig = [], cm._train
    mp.setattr(cm, "_train", lambda *a, **k: boosters.append(orig(*a, **k)) or boosters[-1])
    out, meta, _ = cm.final_cell(M.spanel(noise=0.3, seed=2), "T12_13_a", "BBB", HOR, Y, M.COLS, H.GRID, 1, n, 1, True)
    return out, meta, boosters


def independent_yhat(n):
    """Независимо от st7_cell: МНК по строкам t⁺ < 1.01.Y (base_margin), xgboost.train на тех же строках, n деревьев, прогноз года Y."""
    df = M.spanel(noise=0.3, seed=2)
    coef, d, base = M.brute(df, "BBB", HOR, lambda d: (d["tp5"] < jan(Y)).to_numpy())
    fin, te = (d["tp5"] < jan(Y)).to_numpy(), ((d["date"] >= jan(Y)) & (d["date"] < jan(Y + 1))).to_numpy()
    y = np.log(d["y5"].to_numpy() + EPS)
    X = d[M.COLS].to_numpy(dtype=np.float32)
    p = {**consts.FIXED, **H.GRID[1], "max_depth": 4, "base_score": 0.0, "nthread": 1}
    bst = xgb.train(p, xgb.DMatrix(X[fin], label=y[fin], base_margin=base[fin], missing=np.nan), num_boost_round=n)
    return bst.predict(xgb.DMatrix(X[te], base_margin=base[te], missing=np.nan), iteration_range=(0, n))


def check_exact_n(cm, mp, n=4) -> None:
    out, meta, boosters = final_with_boosters(cm, mp, n)
    assert meta["n_estimators"] == n and [b.num_boosted_rounds() for b in boosters] == [n, n]
    np.testing.assert_allclose(out["yhat"].to_numpy(), independent_yhat(n), atol=1e-4)
    far = independent_yhat(2000)  # модель на 2000 деревьев на тех же строках — другой прогноз
    assert np.abs(out["yhat"].to_numpy() - far).max() > 1e-2


def test_m09_final_model_has_exactly_selected_n_trees(monkeypatch):
    check_exact_n(M.C, monkeypatch)
    # ячейка со своей настройкой: итоговая модель имеет выбранное при настройке n
    boosters, orig = [], M.C._train
    monkeypatch.setattr(M.C, "_train", lambda *a, **k: boosters.append(orig(*a, **k)) or boosters[-1])
    _, meta, _ = M.tune(M.spanel(noise=0.3, seed=2))
    assert boosters[-1].num_boosted_rounds() == meta["n_estimators"] and meta["n_estimators"] in H.TEST_NS


def test_m09_mutant_2000_trees_is_caught(tmp_path, monkeypatch):
    cm = H.mod(H.mutant(tmp_path, "st7_cell.py", "bfin, grid[pt], n, n_jobs)", "bfin, grid[pt], 2000, n_jobs)"), "st7_cell")
    with pytest.raises(AssertionError):
        check_exact_n(cm, monkeypatch)
