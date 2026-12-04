"""xgbtik st3: скользящее окно W = 2, 3, 4 (Т4а/Т4б/Т4) и общий выбор Т6_4х_W — окна по известному ответу (перебор строк), будущее не видно,
кривые только своего W; мутанты (копии модулей): окно W + 1 год, окно по t⁺ на левой границе, валидационный год в настройке, чужой W у Т6, общий
выбор без окна."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, store
from models_v2.gl3v.xgbtik import st3_cell as C0
from models_v2.gl3v.xgbtik import st3_stages as S0

S0.register()
TK = list(data.TICKERS)
COLS = ["rv_d", "rv_w", "rv_m", "jump"]
GRID = H.GRID


def hpanel(tickers=("AAA", "BBB", "CCC"), seed=3):
    df = H.panel(tickers=tuple(tickers), seed=seed).rename(columns={"f0": "rv_d", "f1": "rv_w", "f2": "rv_m"})
    df["jump"] = 0.3 * df["rv_w"]
    return df


def jan(y):
    return pd.Timestamp(y, 1, 1)


def brute(df, ticker, h, year, w):
    """Независимый перебор строк: (n_tune_train, n_val, n_final_train, n_test) ячейки бумаги, h, якоря Y, окна W лет."""
    d = df[(df["ticker"] == ticker) & df[f"y{h}"].notna()]
    n = [0, 0, 0, 0]
    for dt, tp in zip(d["date"], d[f"tp{h}"]):
        n[0] += tp < jan(year - 1) and dt >= jan(year - 1 - w)
        n[1] += jan(year - 1) <= dt < jan(year) and tp < jan(year)
        n[2] += tp < jan(year) and dt >= jan(year - w)
        n[3] += jan(year) <= dt < jan(year + 1)
    return tuple(int(x) for x in n)


def counts(meta):
    return (meta["n_train_tune"], meta["n_val"], meta["n_train_final"], meta["n_test"])


def tune(cell, df, stage, h=22, year=2018, ticker="BBB"):
    return cell.tune_cell(df, stage, ticker, h, year, COLS, GRID, 1, H.TEST_NS)


def test_stage_table():
    assert len(S0.ST3) == 18 and {v[1] for v in S0.ST3.values()} == {2, 3, 4}
    assert {s: S0.ST3[s][0] for s in ("T4a_2", "T4b_3", "T4_4", "T6_4a_2", "T6_4b_3", "T6_4_4")} == {
        "T4a_2": "OWN", "T4b_3": "X122", "T4_4": "ALL", "T6_4a_2": "OWN", "T6_4b_3": "X122", "T6_4_4": "ALL"}
    assert all(S0.ST3[f"T6_4{x}_{w}"][2] == f"T4{x}_{w}" and S0.ST3[f"T4{x}_{w}"][2] is None for x in ("a", "b", "") for w in (2, 3, 4))
    assert consts.STAGES["T4a_2"] == ("OWN", False, 2) and consts.STAGES["T6_4_4"] == ("ALL", False, 4)


@pytest.mark.parametrize("stage,w,year", [("T4a_2", 2, 2018), ("T4a_3", 3, 2018), ("T4_4", 4, 2019), ("T4b_2", 2, 2019)])
def test_window_counts_known_answer(stage, w, year):
    df = hpanel()
    _, meta = tune(C0, df, stage, 22, year)
    assert counts(meta) == brute(df, "BBB", 22, year, w) and meta["window"] == w
    assert brute(df, "BBB", 22, year, w) != brute(df, "BBB", 22, year, w + 1)  # W и W + 1 на этих данных различимы
    assert meta["n_features"] == (4 if stage != "T4b_2" else 4)  # синтетика: только собственные имена


MUT = [("final_train &= d >= np.datetime64(jan1(year - window))", "final_train &= d >= np.datetime64(jan1(year - window - 1))"),  # W + 1 год
       ("tune_train &= d >= np.datetime64(jan1(year - 1 - window))", "tune_train &= d >= np.datetime64(jan1(year - 2 - window))"),
       ("final_train &= d >= np.datetime64(jan1(year - window))", "final_train &= t >= np.datetime64(jan1(year - window))"),  # t⁺ вместо даты
       ("tune_train &= d >= np.datetime64(jan1(year - 1 - window))", "tune_train &= t >= np.datetime64(jan1(year - 1 - window))")]


@pytest.mark.parametrize("old,new", MUT)
def test_window_mutants_caught(tmp_path, old, new):
    df = hpanel()
    pkg = H.mutant(tmp_path, "windows.py", old, new)
    H.mod(pkg, "st3_stages").register()
    try:
        _, meta = tune(H.mod(pkg, "st3_cell"), df, "T4a_2")
    except AssertionError:
        return  # пойман страховкой windows.check (окно шире W лет)
    assert counts(meta) != brute(df, "BBB", 22, 2018, 2)


def test_tune_window_mutant_validation_year_in_training_caught(tmp_path):
    pkg = H.mutant(tmp_path, "windows.py", "tune_train = t < jv", "tune_train = t < jy")
    H.mod(pkg, "st3_stages").register()
    with pytest.raises(AssertionError):  # цель обучающей строки настройки в валидационном году
        tune(H.mod(pkg, "st3_cell"), hpanel(), "T4a_2")


def test_tune_never_trains_on_validation_year_nor_future():
    """Цели строк с t⁺ ≥ 1.01.Y и признаки дат ≥ 1.01.(Y+1) не влияют на выбор точки, итоговую модель и обе дисперсии."""
    df = hpanel(("BBB",), seed=7)
    out, meta = tune(C0, df, "T4a_2", 5, 2018)
    a = df.copy()
    a.loc[a["tp5"] >= jan(2018), "y5"] = 1e6
    a.loc[a["date"] >= jan(2019), ["rv_d", "rv_w", "rv_m", "jump"]] = 999.0
    out3, meta3 = tune(C0, a, "T4a_2", 5, 2018)
    assert np.array_equal(out["yhat"], out3["yhat"]) and meta["s2_tr"] == meta3["s2_tr"] and meta["s2_val"] == meta3["s2_val"]
    assert meta["point"] == meta3["point"] and meta["n_estimators"] == meta3["n_estimators"]


def test_tune_future_mutant_caught(tmp_path):
    df = hpanel(("BBB",), seed=7)
    pkg = H.mutant(tmp_path, "windows.py", "final_train = t < jy", "final_train = d < jy")
    H.mod(pkg, "st3_stages").register()
    with pytest.raises(AssertionError):  # строка с t⁺ в прогнозном году в итоговом обучении
        tune(H.mod(pkg, "st3_cell"), df, "T4a_2", 5, 2018)


# --- общий выбор Т6_4х_W -------------------------------------------------------------------------------------------------------------
A = {(0, 500): 1.0, (0, 750): 1.2, (1, 500): 0.5, (1, 750): 0.9}  # своя: лучшая (1, 500)
B = {(0, 500): 0.4, (0, 750): 0.1, (1, 500): 1.0, (1, 750): 1.1}  # чужая: лучшая (0, 750)


def fake_source(root, source, h, year, curves, grid=GRID):
    for k, t in enumerate(TK):
        d = curves
        pt = min(d, key=lambda x: (d[x], x))[0]
        pq, js = store.paths(source, t, h, year, root)
        js.parent.mkdir(parents=True, exist_ok=True)
        pq.write_bytes(b"")
        js.write_text(json.dumps({"stage": source, "ticker": t, "h": h, "year": year, "point": pt, "params": grid[pt],
                                  "qlike_val": [[i, n, q] for (i, n), q in d.items()], "key": f"k{source}{k}"}))


def sources(root):
    fake_source(root, "T4a_3", 5, 2018, A)
    fake_source(root, "T4a_2", 5, 2018, B)
    fake_source(root, "T4a_4", 5, 2018, B)


def common(cell, root, stage="T6_4a_3"):
    return cell.run_stage_cell(hpanel(("BBB",), seed=5), stage, "BBB", 5, 2018, COLS, GRID, 1, root)[1]


def test_common_own_w_curves_and_window(tmp_path):
    sources(tmp_path)
    df = hpanel(("BBB",), seed=5)
    m = common(C0, tmp_path)
    assert (m["point"], m["n_estimators"]) == (1, 500) and m["source"] == "T4a_3" and m["window"] == 3 and m["common"]
    assert counts(m) == brute(df, "BBB", 5, 2018, 3) != brute(df, "BBB", 5, 2018, 4) and m["params"] == GRID[1]


def test_common_mutant_other_w_source_caught(tmp_path):
    sources(tmp_path)
    pkg = H.mutant(tmp_path / "m", "st3_stages.py", 'f"T4{sfx}_{w}")\n', 'f"T4{sfx}_{WINDOWS[0]}")\n')
    H.mod(pkg, "st3_stages").register()
    m = common(H.mod(pkg, "st3_cell"), tmp_path)
    assert m["source"] == "T4a_2" and (m["point"], m["n_estimators"]) != (1, 500)


def test_common_mutant_without_window_caught(tmp_path):
    sources(tmp_path)
    pkg = H.mutant(tmp_path / "m", "st3_cell.py", 'df[f"tp{h}"], year, w)', 'df[f"tp{h}"], year, None)')
    H.mod(pkg, "st3_stages").register()
    m = common(H.mod(pkg, "st3_cell"), tmp_path)
    assert counts(m) != brute(hpanel(("BBB",), seed=5), "BBB", 5, 2018, 3)


def test_common_identity_with_own_tuning():
    """Общая точка = собственный минимум бумаги → прогноз, s²-обуч и s²-вал совпадают с `tune_cell` (то же окно W в обеих моделях)."""
    df = hpanel(seed=6)
    out, meta = tune(C0, df, "T4a_2", 5, 2018)
    out2, meta2 = C0.common_cell(df, "T6_4a_2", "BBB", 5, 2018, COLS, GRID, {"BBB": meta["qlike_val"]}, 1, _test=True)
    assert (meta2["point"], meta2["n_estimators"]) == (meta["point"], meta["n_estimators"])
    assert np.array_equal(out["yhat"], out2["yhat"]) and meta["s2_tr"] == meta2["s2_tr"] and meta["s2_val"] == meta2["s2_val"]
    assert counts(meta) == counts(meta2)


def test_key_changes_with_window_and_source(tmp_path):
    ctx = {"matrix": "m", "grid": "g", "code": "c", "cols": COLS}
    k = {s: S0.key(ctx, s, "SBER", 5, 2018, tmp_path) for s in ("T4a_2", "T4a_3", "T4_2")}
    assert len(set(k.values())) == 3  # окно и набор входов — в ключе
    other = {S0.key({**ctx, "grid": "g2"}, "T4a_2", "SBER", 5, 2018, tmp_path), S0.key({**ctx, "code": "c2"}, "T4a_2", "SBER", 5, 2018, tmp_path),
             S0.key({**ctx, "matrix": "m2"}, "T4a_2", "SBER", 5, 2018, tmp_path), k["T4a_2"]}
    assert len(other) == 4  # подмена матрицы, сетки или кода — другой ключ
    fake_source(tmp_path, "T4a_3", 5, 2018, A)
    d1 = S0.spec("T6_4a_3", COLS, 5, 2018, tmp_path)["source_digest"]
    js = store.paths("T4a_3", TK[0], 5, 2018, tmp_path)[1]
    js.write_text(js.read_text().replace('"kT4a_30"', '"zzz"'))
    assert d1 is not None and S0.spec("T6_4a_3", COLS, 5, 2018, tmp_path)["source_digest"] != d1  # подмена источника — промах кэша
