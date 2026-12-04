"""xgbtik st11 (круг 4, Т16): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Мутант пойман, если ячейка расходится с независимым пересчётом (`T.oracle`: компоненты явными циклами, МНК numpy, xgboost напрямую) или падает сама.
Мутанты: q0 захватывает день t+1 / окно 67 дней / считается по чужим бумагам; sn0 из дня t+1 / без защиты от rv ≤ 0 и переполнения; рыночный регрессор из дня t+1;
заглушка пропуска рыночного регрессора по всем строкам вместо обучающих; опора оценена с валидационным / прогнозным годом; деревья T16q на 25 входах вместо 26;
общий выбор — медиана вместо среднего; итоговая модель не с выбранным n_estimators (общий выбор и своя настройка). Для каждого проверен и немутированный пакет.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st11_cell as K
import test_gl3v_xgbtik_st11_helpers as T

from models_v2.gl3v.xgbtik import st11_cell as C

CELL, HAR, STG = "st11_cell.py", "st11_har.py", "st11_stages.py"
N = 40  # деревьев в итоговой модели: заметная разница прогнозов
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError)
Q0 = "g.transform(lambda s: s.rolling(Q_DAYS, min_periods=1).mean())"
SNEG = 'neg = p["rsv_neg"].to_numpy(dtype=float)'
MKT = "mk = p[MKT_COL].to_numpy(dtype=float)"
GAP = dict(mk_nan=0.15, seed=7)  # пропуски рыночного регрессора и в обучении, и в году прогноза; уровень индекса растёт по годам


def final_differs(cm, var: str, df=None, n=N) -> bool:
    """Прогноз, коэффициенты и mu итоговой ячейки расходятся с независимым пересчётом (или ячейка упала)."""
    df = T.spanel(var) if df is None else df
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.final_cell(df, T.STAGE[var][2], "BBB", 5, 2018, T.COLS, H.GRID, 0, n, 1, True)
            pred, _, coef, mu, _, _ = T.oracle(df, "BBB", 5, 2018, T.TREE[var], H.GRID[0], n, var)
        ok = np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], T.pick(pred, out["date"]), atol=1e-5)
        return not (ok and np.allclose(meta["har_final"], coef, atol=1e-8) and abs(meta["mu_final"] - mu) < 1e-9)
    except CAUGHT:
        return True


def tune_coef_differs(cm, var: str) -> bool:
    df = T.spanel(var)
    try:
        _, meta, _ = cm.tune_cell(df, T.STAGE[var][1], "BBB", 5, 2018, T.COLS, H.GRID, 1, H.TEST_NS)
        coef = T.oracle(df, "BBB", 5, 2017, T.TREE[var], H.GRID[0], 2, var)[2]
    except CAUGHT:
        return True
    return not np.allclose(meta["har_tune"], coef, atol=1e-8)


@pytest.mark.parametrize("var", K.VARS)
def test_unmutated_package_agrees_with_oracle(var):
    assert not final_differs(C, var)
    assert not final_differs(C, var, T.spanel(var, post=T.dirty))
    assert not tune_coef_differs(C, var)
    assert not final_differs(C, var, T.spanel(var, **GAP))  # пропуски рыночного регрессора есть и в обучении, и в году прогноза


FINAL_MUTANTS = {
    "q0_takes_next_day": ("q", HAR, Q0, Q0.replace("s.rolling", "s.shift(-1).rolling")),
    "q0_window_67_days": ("q", HAR, "Q_DAYS = 66", "Q_DAYS = 67"),
    "q0_other_tickers": ("q", HAR, '"q0": g.transform(', '"q0": p.sort_values("date", kind="stable").groupby(lambda i: 0)["rv"].transform('),
    "sn0_from_next_day": ("s", HAR, SNEG, 'neg = p.groupby("ticker", sort=False)["rsv_neg"].shift(-1).to_numpy(dtype=float)'),
    "market_from_next_day": ("r", HAR, MKT, 'mk = p.groupby("ticker", sort=False)[MKT_COL].shift(-1).to_numpy(dtype=float)'),
    "trees_q_25_inputs": ("q", STG, '"q": ("w0", "m0", "q0")', '"q": ("w0", "m0")'),
    "fit_with_forecast_year": ("q", CELL, 'bfin=_base(df, y, fin, sp["var"])', 'bfin=_base(df, y, fin | te, sp["var"])'),
}


@pytest.mark.parametrize("name", list(FINAL_MUTANTS))
def test_final_mutants_caught(tmp_path, name):
    var, fname, old, new = FINAL_MUTANTS[name]
    cm = H.mod(H.mutant(tmp_path, fname, old, new), "st11_cell")
    assert final_differs(cm, var), name


def test_market_gap_filled_over_all_rows_mutant_caught(tmp_path):  # заглушка по всем строкам (в том числе году прогноза), а не по обучающим
    cm = H.mod(H.mutant(tmp_path, HAR, 'mu = mean_ln_mk(d) if var == "r" else 0.0', 'mu = mean_ln_mk(df) if var == "r" else 0.0'), "st11_cell")
    assert final_differs(cm, "r", T.spanel("r", **GAP))
    assert not final_differs(C, "r", T.spanel("r", **GAP))


@pytest.mark.parametrize("old,new", [("ok = np.isfinite(rv) & (rv > 0) & np.isfinite(neg)", "ok = np.isfinite(rv) & np.isfinite(neg)"),
                                     ('"sn0": np.where(np.isfinite(sn), sn, SN_FALLBACK)', '"sn0": sn')])
def test_sn0_guard_mutants_caught(tmp_path, old, new):  # sn0 = 0,5 при rv ≤ 0, пропуске, нечисловом rsv_neg и переполнении (ячейка эти строки не использует — проверка на функции)
    hm = H.mod(H.mutant(tmp_path, HAR, old, new), "st11_har")
    with np.errstate(all="ignore"):
        got = hm.components(K.sn_frame())["sn0"].to_numpy()
    assert not (np.isfinite(got).all() and np.array_equal(got, K.SN_EXPECTED))


@pytest.mark.parametrize("old,new", [('btr=_base(df, y, tr, sp["var"])', 'btr=_base(df, y, tr | va, sp["var"])')])
def test_fit_with_validation_year_caught(tmp_path, old, new):  # модель настройки: опора оценена с валидационным годом
    cm = H.mod(H.mutant(tmp_path, CELL, old, new), "st11_cell")
    assert all(tune_coef_differs(cm, v) for v in K.VARS)
    assert not any(tune_coef_differs(C, v) for v in K.VARS)


@pytest.mark.parametrize("old,new", [("c.bfin[0], grid[pt], n, n_jobs)", "c.bfin[0], grid[pt], 2000, n_jobs)")])
def test_final_model_with_wrong_n_caught(tmp_path, old, new):  # итоговая модель общего выбора обучена не на выбранном n (4), а на 2000 деревьях
    cm = H.mod(H.mutant(tmp_path, CELL, old, new), "st11_cell")
    assert final_differs(cm, "q", n=4)
    assert not final_differs(C, "q", n=4)


def test_tune_final_model_with_wrong_n_caught(tmp_path):  # своя настройка: итог обучен не на выбранном bn
    cm = H.mod(H.mutant(tmp_path, CELL, "c.bfin[0], grid[bi], bn, n_jobs)", "c.bfin[0], grid[bi], 2000, n_jobs)"), "st11_cell")
    df = T.spanel("q")
    bad = cm.tune_cell(df, "T16q_5", "BBB", 5, 2018, T.COLS, H.GRID, 1, H.TEST_NS)
    ok = C.tune_cell(df, "T16q_5", "BBB", 5, 2018, T.COLS, H.GRID, 1, H.TEST_NS)
    pred = T.oracle(df, "BBB", 5, 2018, T.TREE["q"], H.GRID[ok[1]["point"]], ok[1]["n_estimators"], "q")[0]
    np.testing.assert_allclose(ok[0]["yhat"], T.pick(pred, ok[0]["date"]), atol=1e-5)
    assert not np.allclose(bad[0]["yhat"], T.pick(pred, bad[0]["date"]), atol=1e-5)


def test_pick_median_instead_of_mean_mutant_caught(tmp_path):
    cells = tmp_path / "cells"
    for y in (2017, 2018):
        K.write_source(cells, "T16q_5", 5, y, K.skew_q(1.0, 2.5, 5))  # среднее точки 0 ≈ 3,35 > 2,5 (точка 1); медиана точки 0 = 1 < 2,5
    old = "means.append([float(np.mean([m[k] for m in maps.values()])) for k in ks])"
    cm = H.mod(H.mutant(tmp_path / "m", "st6_pick.py", old, old.replace("np.mean", "np.median")), "st11_cell")
    df = T.spanel("q")
    assert cm.run_stage_cell(df, "T12_16q", "BBB", 5, 2018, T.COLS, H.GRID, 1, cells, True)[1]["point"] == 0
    assert C.run_stage_cell(df, "T12_16q", "BBB", 5, 2018, T.COLS, H.GRID, 1, cells, True)[1]["point"] == 1


def multi_point(pkg_cell, cells) -> int:
    return pkg_cell.run_stage_cell(T.spanel("q"), "T12_16q", "BBB", 5, 2018, T.COLS, H.GRID, 1, cells, True)[1]["point"]


def write_two_sources(cells):
    """T16q_5: среднее по годам 2017–2018 — точка 0 (2,0 против 3,5); по одному 2018 году и у источника T16s_5 выбрана была бы точка 1."""
    for y, q, qs in ((2017, K.const_q(1.0, 5.0), K.const_q(5.0, 1.0)), (2018, K.const_q(3.0, 2.0), K.const_q(2.0, 3.0))):
        K.write_source(cells, "T16q_5", 5, y, q)
        K.write_source(cells, "T16s_5", 5, y, qs)


def test_multi_only_year_Y_mutant_caught(tmp_path):
    write_two_sources(tmp_path / "cells")
    old = 'per_year = load_per_year(sp["source"], h, year, grid, root)'
    cm = H.mod(H.mutant(tmp_path / "m", CELL, old, 'per_year = {year: load_per_year(sp["source"], h, year, grid, root)[year]}'), "st11_cell")
    assert multi_point(cm, tmp_path / "cells") == 1 and multi_point(C, tmp_path / "cells") == 0


def test_multi_source_of_other_stage_mutant_caught(tmp_path):
    write_two_sources(tmp_path / "cells")
    cm = H.mod(H.mutant(tmp_path / "m", STG, '"source": f"T16{_v}_5"}', '"source": "T16s_5"}'), "st11_cell")
    assert multi_point(cm, tmp_path / "cells") == 1 and multi_point(C, tmp_path / "cells") == 0
