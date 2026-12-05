"""xgbtik st14 (круг 6, Т18) на реальном снимке матрицы (нет файла — пропуск): отбор признаков = списки Т11-12, границы v0, «будущее не влияет» для T18gp12.

Данные ≥ 2022 тест не читает для проверок признаков; прогнозы и потери дат после 2021 года не считаются: ячейка — прогнозный год 2018 (валидация 2017). Отбор: для якорей 2018–2025
и трёх горизонтов список входов T18g12 / T18gp12 = список Т11-12 (`st6_stages.cols_for`, сохранённые total_gain моделей T6_5a якоря Y−1) + w0 + m0; якорь 2017 — все 23 + 2.
Будущее: подмена собственных признаков со 2-го торгового дня прогнозного года не меняет ни модель (коэффициенты опоры, пол, границы v0, s², кривую, выбранные входы), ни прогноз
первого дня; границы итоговой модели от строк прогнозного года не зависят.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from models_v2.gl3v.xgbtik import consts, grid, st6_stages
from models_v2.gl3v.xgbtik import st14_cell as C, st14_har as R, st14_stages as S
from models_v2.gl3v.xgbtik.st2_stages import SETKA_T5

pytestmark = pytest.mark.skipif(not consts.MATRIX.exists() or not (consts.DIR / "gains").exists(), reason="нет снимка матрицы или total_gain")


@pytest.mark.parametrize("stage", ["T18g12_5", "T12_18g12", "T18gp12_5", "T12_18gp12"])
def test_selected_columns_equal_t11_12_lists_plus_w0_m0_for_all_anchors_and_horizons(stage):
    cols = data.feature_cols()
    own = consts.stage_cols("T3a", cols)
    for h in consts.HORIZONS:
        assert S.cols_for(stage, h, 2017, cols) == own + ["w0", "m0"] and len(own) == 23  # якорь 2017 — все 23 + 2
        for y in range(2018, 2026):
            sel = S.cols_for(stage, h, y, cols)
            t11 = st6_stages.cols_for("T11_12", h, y, cols)
            assert sel == t11 + ["w0", "m0"] and len(sel) == 14 and len(set(t11)) == 12 and set(t11) <= set(own)
    assert S.cols_for("T18g_5", 5, 2020, cols) == own + ["w0", "m0"] and S.cols_for("T12_18gp", 22, 2025, cols) == own + ["w0", "m0"]  # без отбора — 25 входов


def test_selection_changes_by_anchor_it_is_not_one_fixed_list():
    cols = data.feature_cols()
    lists = {y: tuple(S.cols_for("T18g12_5", 5, y, cols)) for y in range(2018, 2026)}
    assert len(set(lists.values())) > 1  # у разных якорей разные модели Y−1 — разные списки


def test_bounds_of_real_cell_equal_min_max_of_training_rows_and_count_matches_independent_loop():
    panel = pd.read_parquet(consts.MATRIX)
    panel = panel[panel["date"] <= pd.Timestamp("2021-12-31")].sort_values(["ticker", "date"]).reset_index(drop=True)
    cols = data.feature_cols()
    out, meta, _ = C.zero_cell(panel, "T18g_0", "SBER", 1, 2018, cols)
    df, _, _, m = C._prep(panel, "SBER", 1, 2018)
    v = df["v0"].to_numpy()
    lo, hi = float(np.min(v[m["final_train"]])), float(np.max(v[m["final_train"]]))
    assert meta["v0_bounds_final"] == [lo, hi] and meta["v0_bounds_tune"] == [float(np.min(v[m["tune_train"]])), float(np.max(v[m["tune_train"]]))]
    te = v[m["test"]]
    assert meta["n_clip_test"] == int(sum(1 for x in te if x < lo or x > hi)) and meta["n_test"] == int(m["test"].sum()) == len(out)


def test_future_after_second_day_of_forecast_year_changes_neither_model_nor_first_forecast_t18gp12():
    panel = pd.read_parquet(consts.MATRIX)
    cols, g = data.feature_cols(), grid.read_setka(SETKA_T5)[:2]
    ticker, year, stage = "SBER", 2018, "T18gp12_5"
    pert = panel.copy()
    d = pert.loc[pert["ticker"] == ticker, "date"]
    first = d[d >= pd.Timestamp(year, 1, 1)].min()
    after = pert["date"] > first  # со 2-го торгового дня прогнозного года
    cs = [c for c in consts.OWN_NAMES if c in pert.columns]  # rv, rsv_neg, volume и прочие собственные
    pert.loc[after, cs] = pert.loc[after, cs].to_numpy(dtype=float) * 3.0
    outs, metas = [], []
    for p in (panel, pert):
        out, meta, _ = C.tune_cell(p, stage, ticker, 5, year, cols, g, 1, (20, 40))
        outs.append(out)
        metas.append(meta)
    a, b = outs
    assert a["date"].iloc[0] == first and (a["date"] == b["date"]).all()
    assert a["yhat"].iloc[0] == b["yhat"].iloc[0], stage
    assert not np.allclose(a["yhat"].iloc[1:], b["yhat"].iloc[1:])  # подмена видна в следующих днях: тест не пустой
    for k in ("har_final", "har_tune", "floor_final", "floor_tune", "v0_bounds_final", "v0_bounds_tune", "n_clip_val", "s2_tr", "s2_val", "point", "n_estimators", "qlike_val", "cols"):
        assert metas[0][k] == metas[1][k], (stage, k)
    assert metas[0]["floor_final"] is not None and len(metas[0]["cols"]) == 14 and metas[0]["n_features"] == 14
