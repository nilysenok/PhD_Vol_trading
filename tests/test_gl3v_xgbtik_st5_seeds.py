"""xgbtik st5 (Т10): усреднение пяти зёрен — известный ответ (независимый пересчёт из xgboost) и мутанты.

Мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает): среднее exp(ŷ) вместо ŷ; 4 зерна вместо 5; одно зерно пять раз;
s²-обуч / s²-вал по одному зерну; модели «без валидационного года» обучены с ним; точка выбрана заново (не из источника); точка взята по одной
бумаге / без проверки совпадения у 17 бумаг. Зерно 42 побитно равно ŷ общей ячейки (st2_cell.common_cell).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H
import xgboost as xgb

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import st2_cell as C0
from models_v2.gl3v.xgbtik import st5_cell as C5
from models_v2.gl3v.xgbtik import store, windows
from models_v2.gl3v.xgbtik.consts import EPS, FIXED

SEEDS = (42, 43, 44, 45, 46)  # ожидание теста — не импортируется из кода
COLS = ["rv_d", "rv_w", "rv_m"]
TK = list(data.TICKERS)
STAGE, SRC = "T10_a", "T6_5a"


def panel(seed=7):
    return H.panel(seed=seed).rename(columns={"f0": "rv_d", "f1": "rv_w", "f2": "rv_m"})


def cell(mod, df, pt=1, n=4):
    return mod.seeds_cell(df, STAGE, "BBB", 5, 2018, COLS, H.GRID, pt, n, 1, _test=True)


def expected(df, pt=1, n=4):
    """Независимый пересчёт: пять зёрен на итоговой выборке и на выборке «без валидационного года»."""
    d = df[df["ticker"] == "BBB"]
    d = d[d["y5"].notna()].reset_index(drop=True)
    rv = d["y5"].to_numpy(dtype=float)
    y = np.log(rv + EPS)
    m = windows.split(d["date"], d["tp5"], 2018, None)

    def dm(mask, lab=None):
        return xgb.DMatrix(d.loc[mask, COLS].to_numpy(np.float32), label=lab, missing=np.nan)

    res = {}
    for name, trm, prm in (("fin", m["final_train"], m["test"]), ("val", m["tune_train"], m["tune_val"])):
        fit, ev = [], []
        for s in SEEDS:
            b = xgb.train({**FIXED, **H.GRID[pt], "max_depth": int(H.GRID[pt]["max_depth"]), "nthread": 1, "seed": s}, dm(trm, y[trm]), n)
            fit.append(b.predict(dm(trm), iteration_range=(0, n)))
            ev.append(b.predict(dm(prm), iteration_range=(0, n)))
        res[name] = (np.mean(fit, axis=0), np.mean(ev, axis=0))
    r_tr = (y[m["final_train"]] - res["fin"][0])[rv[m["final_train"]] > 0]
    r_va = (y[m["tune_val"]] - res["val"][1])[rv[m["tune_val"]] > 0]
    return {"yhat": res["fin"][1], "s2_tr": float(np.var(r_tr, ddof=1)), "s2_val": float(np.var(r_va, ddof=1))}


def check_all(out, meta, exp):
    cols = [out[f"yhat_{s}"].to_numpy(dtype=float) for s in SEEDS]  # KeyError — мутант с иным числом зёрен: поймано
    assert meta["seeds"] == list(SEEDS)
    for i in range(5):
        for j in range(i + 1, 5):
            assert not np.allclose(cols[i], cols[j], atol=1e-7), "зёрна дали одинаковые прогнозы"
    np.testing.assert_allclose(out["yhat"].to_numpy(dtype=float), np.mean(cols, axis=0), rtol=0, atol=1e-6)
    np.testing.assert_allclose(out["yhat"].to_numpy(dtype=float), exp["yhat"], rtol=0, atol=2e-6)
    assert meta["s2_tr"] == pytest.approx(exp["s2_tr"], rel=1e-5)
    assert meta["s2_val"] == pytest.approx(exp["s2_val"], rel=1e-5)
    assert out["s2_tr"].iloc[0] == meta["s2_tr"] and out["s2_val"].iloc[0] == meta["s2_val"]


def test_known_answer_baseline_clean():
    """Без мутации проверки проходят (иначе мутанты ничего не доказывают); разница «exp или лог» видна на этих данных."""
    df = panel()
    out, meta = cell(C5, df)
    check_all(out, meta, expected(df))
    cols = np.stack([out[f"yhat_{s}"].to_numpy(dtype=float) for s in SEEDS])
    assert np.abs(np.log(np.mean(np.exp(cols), axis=0)) - cols.mean(axis=0)).max() > 5e-6


MUT = {
    "mean_of_exp": ("st5_cell.py", "np.mean(np.stack(yhats), axis=0, dtype=np.float64).astype(np.float32)",
                    "np.log(np.mean(np.exp(np.stack(yhats)), axis=0, dtype=np.float64)).astype(np.float32)"),
    "four_seeds": ("st5_stages.py", "SEEDS = (42, 43, 44, 45, 46)", "SEEDS = (42, 43, 44, 45)"),
    "one_seed_five_times": ("st5_cell.py", '"seed": seed}', '"seed": 42}'),
    "s2_single_seed": ("st5_cell.py", "cell._var(rv[fin], y[fin], avg(yfin))", "cell._var(rv[fin], y[fin], avg(yfin[:1]))"),
    "s2_val_single_seed": ("st5_cell.py", "cell._var(rv[va], y[va], avg(yval))", "cell._var(rv[va], y[va], avg(yval[:1]))"),
    "val_models_with_val_year": ("st5_cell.py", "bv = train_seed(p, dtr, n, n_jobs, s)", "bv = train_seed(p, dfin, n, n_jobs, s)"),
}


@pytest.mark.parametrize("name", list(MUT))
def test_seed_mutants_caught(tmp_path, name):
    df = panel()
    exp = expected(df)
    mod = H.mod(H.mutant(tmp_path, *MUT[name]), "st5_cell")
    try:
        out, meta = cell(mod, df)
    except (AssertionError, ValueError, KeyError):
        return
    with pytest.raises((AssertionError, KeyError)):
        check_all(out, meta, exp)


def source_cells(root, odd_first=False):
    """Источник T6_5a: json 17 бумаг с общей точкой (1, 4); odd_first — у первой бумаги иная точка; parquet бумаги BBB — из общей ячейки.
    Кривые T5a с лучшим выбором (0, 2): «выбор заново» нашёл бы иную точку."""
    df = panel()
    cur = {"BBB": [[0, 2, 1.0], [1, 4, 0.5]], "AAA": [[0, 2, 1.0], [1, 4, 0.6]]}
    out0, _ = C0.common_cell(df, "T6_5a", "BBB", 5, 2018, COLS, H.GRID, cur, 1, _test=True)
    for k, t in enumerate(TK):
        pt, n = (0, 2) if (odd_first and k == 0) else (1, 4)
        meta = {"stage": SRC, "ticker": t, "h": 5, "year": 2018, "point": pt, "n_estimators": n, "params": H.GRID[pt], "key": f"k{k}"}
        _, js = store.paths(SRC, t, 5, 2018, root)
        js.parent.mkdir(parents=True, exist_ok=True)
        js.write_text(json.dumps(meta))
        _, js2 = store.paths("T5a", t, 5, 2018, root)
        js2.parent.mkdir(parents=True, exist_ok=True)
        js2.write_text(json.dumps({**meta, "stage": "T5a", "point": 0, "params": H.GRID[0],
                                   "qlike_val": [[0, 2, 0.1], [0, 4, 0.2], [1, 2, 0.3], [1, 4, 0.9]]}))
    out0.to_parquet(store.paths(SRC, "BBB", 5, 2018, root)[0], index=False)
    return df


def stage_cell(mod, root, df):
    return mod.run_stage_cell(df, STAGE, "BBB", 5, 2018, COLS, H.GRID, 1, root, _test=True)


def point_ok(mod, root, df) -> bool:
    """Ячейка рассчитана в общей точке источника (1, 4) и зерно 42 совпало с источником."""
    try:
        _, meta = stage_cell(mod, root, df)
    except (AssertionError, ValueError):
        return False
    return (meta["point"], meta["n_estimators"]) == (1, 4)


def raises_on_disagreement(mod, root) -> bool:
    try:
        mod.common_point(SRC, 5, 2018, H.GRID, root)
    except ValueError:
        return True
    return False


def test_point_from_source_and_seed42_bitwise(tmp_path):
    df = source_cells(tmp_path)
    out, meta = stage_cell(C5, tmp_path, df)
    assert (meta["point"], meta["n_estimators"]) == (1, 4) and meta["seed42_equals_source"]
    src = pd.read_parquet(store.paths(SRC, "BBB", 5, 2018, tmp_path)[0])
    assert np.array_equal(src["yhat"].to_numpy(), out["yhat_42"].to_numpy())  # побитно
    assert not np.array_equal(src["yhat"].to_numpy(), out["yhat"].to_numpy())  # среднее зёрен — иное число


def test_disagreeing_source_raises(tmp_path):
    source_cells(tmp_path, odd_first=True)
    assert raises_on_disagreement(C5, tmp_path)


def test_redrawn_point_mutant_caught(tmp_path):
    df = source_cells(tmp_path / "d")
    assert point_ok(C5, tmp_path / "d", df)
    m = ("st5_cell.py", "pt, n = common_point(ST5[stage][2], h, year, grid, root)",
         "from .st2_cell import load_curves, pick_common\n    pt, n = pick_common(load_curves('T5a', h, year, grid, root))[:2]")
    assert not point_ok(H.mod(H.mutant(tmp_path / "m", *m), "st5_cell"), tmp_path / "d", df)


@pytest.mark.parametrize("old,new", [("    for t in data.TICKERS:\n        _, js", "    for t in data.TICKERS[:1]:\n        _, js"),
                                     ("if len(found) != 1:", "if len(found) > 99:")])
def test_common_point_mutants_caught(tmp_path, old, new):
    source_cells(tmp_path / "d", odd_first=True)
    assert raises_on_disagreement(C5, tmp_path / "d")
    assert not raises_on_disagreement(H.mod(H.mutant(tmp_path / "m", "st5_cell.py", old, new), "st5_cell"), tmp_path / "d")
