"""xgbtik st2: общий выбор точки (Т6) — минимум среднего по бумагам, одна точка для 17 бумаг, кривые своего источника, будущее не видно."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import st2_cell as C0
from models_v2.gl3v.xgbtik import st2_stages as S0
from models_v2.gl3v.xgbtik import store

TK = list(data.TICKERS)
HAR = list(S0.HAR)
JAN = pd.Timestamp(2018, 1, 1)


def hpanel(tickers, seed=3):
    df = H.panel(tickers=tuple(tickers), seed=seed).rename(columns={"f0": "rv_d", "f1": "rv_w", "f2": "rv_m"})
    df["jump"] = 0.3 * df["rv_w"]
    return df


# QLIKE валидации по четырём (точка, n): тип A лучше всего в (0,500), тип B — в (1,750); бумаг B больше → общая (1,750)
A = {(0, 500): 1.0, (0, 750): 1.2, (1, 500): 1.3, (1, 750): 1.1}
B = {(0, 500): 2.0, (0, 750): 1.5, (1, 500): 1.0, (1, 750): 0.9}


def curve(d):
    return [[i, n, q] for (i, n), q in d.items()]


def fake_source(root, source, h, year, types, grid=H.GRID, shift=0.0):
    """Ячейки-источники (json) для 17 бумаг: types[k] — кривая бумаги k; shift — смещение чисел (чужой год/ступень)."""
    for k, t in enumerate(TK):
        d = {key: q + shift for key, q in types[k].items()}
        pt = min(d, key=lambda x: (d[x], x))[0]
        pq, js = store.paths(source, t, h, year, root)
        js.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        js.write_text(json.dumps({"stage": source, "ticker": t, "h": h, "year": year, "point": pt, "params": grid[pt],
                                  "qlike_val": curve(d), "key": f"k{source}{k}"}))


TYPES = [A if k < 6 else B for k in range(17)]


def test_pick_mean_over_tickers_not_median_not_one():
    """Среднее по бумагам: точка 0 — [0,1; 0,1; 10] (среднее 3,4, медиана 0,1), точка 1 — [1; 1; 1]. Среднее берёт точку 1."""
    cur = {"a": [[0, 500, 0.1], [1, 500, 1.0]], "b": [[0, 500, 0.1], [1, 500, 1.0]], "c": [[0, 500, 10.0], [1, 500, 1.0]]}
    assert C0.pick_common(cur)[:2] == (1, 500)
    assert C0.pick_common({"x": [[0, 500, 3.0], [1, 750, 2.0], [0, 750, 2.0]]})[:2] == (0, 750)  # одна бумага, ничья: меньшая точка
    assert C0.pick_common({k: curve(TYPES[i]) for i, k in enumerate(TK)})[:2] == (1, 750)
    assert C0.pick_common({k: curve(TYPES[i]) for i, k in enumerate(TK)})[2] == pytest.approx((6 * 1.1 + 11 * 0.9) / 17)


@pytest.mark.parametrize("old,new", [("np.mean([m[k] for m in maps.values()])", "np.median([m[k] for m in maps.values()])"),
                                     ("np.mean([m[k] for m in maps.values()])", "list(maps.values())[0][k]"),
                                     ("best = min(mean,", "best = max(mean,")])
def test_pick_mutants_caught(tmp_path, old, new):
    cur = {"a": [[0, 500, 0.1], [1, 500, 1.0]], "b": [[0, 500, 0.1], [1, 500, 1.0]], "c": [[0, 500, 10.0], [1, 500, 1.0]]}
    mod = H.mod(H.mutant(tmp_path, "st2_cell.py", old, new), "st2_cell")
    assert mod.pick_common(cur)[:2] != (1, 500)


def test_pick_rejects_mismatched_sets():
    with pytest.raises(ValueError):
        C0.pick_common({"a": [[0, 500, 1.0]], "b": [[1, 500, 1.0]]})
    with pytest.raises(ValueError):
        C0.pick_common({"a": [[0, 500, float("nan")]]})


def test_load_curves_own_year_and_stage(tmp_path):
    fake_source(tmp_path, "T3a", 5, 2018, TYPES)
    fake_source(tmp_path, "T3a", 5, 2019, [B] * 17)  # чужой якорь: другие числа
    fake_source(tmp_path, "T1", 5, 2018, [B] * 17)  # чужая ступень
    got = C0.load_curves("T3a", 5, 2018, H.GRID, tmp_path)
    assert got[TK[0]] == curve(A) and got[TK[16]] == curve(B) and len(got) == 17
    assert C0.pick_common(got)[:2] == (1, 750)


def test_load_curves_mutant_other_year_caught(tmp_path):
    fake_source(tmp_path, "T3a", 5, 2018, TYPES)
    fake_source(tmp_path, "T3a", 5, 2019, [B] * 17)
    mod = H.mod(H.mutant(tmp_path / "m", "st2_cell.py", "store.paths(source, t, h, year, root)", "store.paths(source, t, h, year + 1, root)"),
                "st2_cell")
    with pytest.raises(AssertionError):  # ячейка года 2019 — не пара (h, 2018)
        mod.load_curves("T3a", 5, 2018, H.GRID, tmp_path)


def test_sources_map():
    assert {s: S0.ST2[s][2] for s in ("T6a", "T6b", "T6v", "T7_6", "T6_5a", "T7", "T5a")} == {
        "T6a": "T3a", "T6b": "T3b", "T6v": "T1", "T7_6": "T7", "T6_5a": "T5a", "T7": None, "T5a": None}


def run_four(mod, tmp_path, stage="T7_6", source="T7", shift_other=100.0):
    """Четыре бумаги (первые из TK) через run_stage_cell; кривые источника — TYPES, у чужой ступени — иные числа."""
    fake_source(tmp_path, source, 5, 2018, TYPES)
    for other in {"T7", "T3a", "T1", "T3b", "T5a"} - {source}:
        fake_source(tmp_path, other, 5, 2018, [{k: -q for k, q in A.items()}] * 17, shift=shift_other)
    df = hpanel(TK[:4])
    return [mod.run_stage_cell(df, stage, t, 5, 2018, HAR, H.GRID, 1, tmp_path)[1] for t in TK[:4]]


def test_common_point_same_for_all_and_own_source(tmp_path):
    metas = run_four(C0, tmp_path)
    assert {(m["point"], m["n_estimators"]) for m in metas} == {(1, 750)}  # у бумаг 0–3 (тип A) своя лучшая — (0,500)
    assert all(m["params"] == H.GRID[1] and m["common"] and m["source"] == "T7" for m in metas)


def test_mutant_per_ticker_choice_caught(tmp_path):
    mod = H.mod(H.mutant(tmp_path / "m", "st2_cell.py", "return common_cell(panel, stage, ticker, h, year, all_cols, grid, load_curves(src, h, year, grid, root), n_jobs)",
                         "c = load_curves(src, h, year, grid, root)\n    return common_cell(panel, stage, ticker, h, year, all_cols, grid, {ticker: c[ticker]}, n_jobs)"),
                "st2_cell")
    metas = run_four(mod, tmp_path)
    assert {(m["point"], m["n_estimators"]) for m in metas} != {(1, 750)}


def test_mutant_foreign_source_caught(tmp_path):
    mod = H.mod(H.mutant(tmp_path / "m", "st2_cell.py", "src = ST2[stage][2]\n    if src is None:", "src = \"T3a\" if ST2[stage][2] else None\n    if src is None:"),
                "st2_cell")
    assert {(m["point"], m["n_estimators"]) for m in run_four(mod, tmp_path)} != {(1, 750)}  # кривые T3a вместо T7


def final_cells(mod, df, curves, test_ns=True):
    return mod.common_cell(df, "T7_6", "BBB", 5, 2018, HAR, H.GRID, curves, 1, _test=test_ns)


CUR = {"BBB": [[0, 2, 1.0], [1, 4, 0.5], [1, 2, 0.7]], "AAA": [[0, 2, 1.0], [1, 4, 0.6], [1, 2, 0.9]]}


def test_common_cell_identity_with_own_tuning():
    """Общая точка = собственный минимум бумаги → модель, прогноз и s² те же, что у `tune_cell` (повторное обучение s²-вал точно)."""
    df = hpanel(("AAA", "BBB", "CCC"), seed=6)
    out, meta = C0.tune_cell(df, "T7", "BBB", 5, 2018, HAR, H.GRID, 1, H.TEST_NS)
    out2, meta2 = C0.common_cell(df, "T7", "BBB", 5, 2018, HAR, H.GRID, {"BBB": meta["qlike_val"]}, 1, _test=True)
    assert (meta2["point"], meta2["n_estimators"]) == (meta["point"], meta["n_estimators"])
    assert np.array_equal(out["yhat"], out2["yhat"]) and meta["s2_tr"] == meta2["s2_tr"] and meta["s2_val"] == meta2["s2_val"]
    assert meta2["n_train_final"] == meta["n_train_final"] and meta2["n_val"] == meta["n_val"]


def future_silent(mod):
    df = hpanel(("AAA", "BBB"), seed=7)
    out, meta = final_cells(mod, df, CUR)
    a = df.copy()
    a.loc[a["date"] >= pd.Timestamp(2019, 1, 1), ["rv_d", "rv_w", "rv_m", "jump", "y1", "y5", "y22"]] = 999.0
    a.loc[a["tp5"] >= JAN, "y5"] = 1e6
    out2, meta2 = final_cells(mod, a, CUR)
    assert np.array_equal(out["yhat"], out2["yhat"]) and meta["s2_tr"] == meta2["s2_tr"] and meta["s2_val"] == meta2["s2_val"]
    assert meta["n_train_final"] == int((df.loc[df["ticker"] == "BBB", "tp5"] < JAN).sum())


def test_common_cell_future_does_not_matter():
    future_silent(C0)


def test_common_cell_mutant_future_caught(tmp_path):
    pkg = H.mutant(tmp_path, "windows.py", "final_train = t < jy", "final_train = d < jy")
    with pytest.raises(AssertionError):
        future_silent(H.mod(pkg, "st2_cell"))


def test_common_cell_mutant_sval_from_final_model_caught(tmp_path):
    df = hpanel(("AAA", "BBB", "CCC"), seed=6)
    out, meta = C0.tune_cell(df, "T7", "BBB", 5, 2018, HAR, H.GRID, 1, H.TEST_NS)
    mod = H.mod(H.mutant(tmp_path, "st2_cell.py", "bv = cell._train(p, cell._dm(df[tr], cols, y[tr]), n, n_jobs)", "bv = bst"), "st2_cell")
    fin = mod.common_cell(df, "T7", "BBB", 5, 2018, HAR, H.GRID, {"BBB": meta["qlike_val"]}, 1, _test=True)[1]
    assert fin["s2_val"] != meta["s2_val"]


def test_common_cell_rejects_n_out_of_range():
    df = hpanel(("BBB",), seed=6)
    with pytest.raises(ValueError):  # n = 2 вне 500–2000 на боевом пути
        C0.common_cell(df, "T7_6", "BBB", 5, 2018, HAR, H.GRID, {"BBB": [[0, 2, 1.0]]}, 1)
