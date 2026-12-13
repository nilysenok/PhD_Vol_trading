"""T3, цикл 9 (h22): сборка агрегата AG, согласованность подотрезков с панелью dev и один малый шаг обучения (2017) — без записи в реестр и в каталог рядов."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t3c9 import feats, train


def _fr(f, rv=1.0):
    return pd.DataFrame({"date": pd.bdate_range("2017-01-02", periods=3), "ticker": "A", "rv": rv, "f": f})


def test_combine_known_answer_weights_and_mutations():
    out = train.combine(_fr(np.array([1.0, 2.0, 3.0])), _fr(np.array([2.0, 4.0, 6.0])))
    assert np.allclose(out["f"], 5 / 22 * np.array([1.0, 2.0, 3.0]) + 17 / 22 * np.array([2.0, 4.0, 6.0]))
    assert not np.allclose(out["f"], 0.5 * (np.array([1.0, 2.0, 3.0]) + np.array([2.0, 4.0, 6.0])))  # мутация: равные веса
    assert not np.allclose(out["f"], 17 / 22 * np.array([1.0, 2.0, 3.0]) + 5 / 22 * np.array([2.0, 4.0, 6.0]))  # мутация: веса перепутаны
    assert np.allclose(train.combine(_fr(np.ones(3) * 2.0), _fr(np.ones(3) * 2.0))["f"], 2.0)  # равные части → то же значение (веса в сумме 1)
    with pytest.raises(AssertionError):
        train.combine(_fr(np.ones(3)), _fr(np.ones(3)).assign(ticker="B"))  # части на разных строках


@pytest.fixture(scope="module")
def dev():
    pr, X, y = train.inputs("dev")
    return pr, X, y


def test_block_targets_on_real_dev_pairs_match_panel_identity_and_stay_inside_t_plus(dev):
    pr, _, _ = dev
    yn, yf = train.block_y(pr, "dev")
    assert np.allclose((5 * np.exp(yn) + 17 * np.exp(yf)) / 22, pr["yc22"].to_numpy(), rtol=1e-6)  # подотрезки собирают yc22 панели
    assert np.allclose(np.exp(yn), pr["yc5"].to_numpy(), rtol=1e-6)  # ближний подотрезок = yc5 панели (среднее RV за t+1…t+5)
    assert pr["tp"].max() <= pd.Timestamp("2021-12-31")  # последняя сессия цели — t⁺ ≤ отсечка dev


def test_real_extra_columns_pit_and_native_missing_not_constant(dev):
    pr, X, _ = dev
    for st, cols in (("MK", feats.MK_COLS), ("LV", feats.LV_COLS)):
        E = train.extra_cols(st, pr, "dev")
        assert E.shape == (len(pr), len(cols)) and np.isfinite(E[~np.isnan(E)]).all()
        assert np.isnan(E).any() or st == "MK"  # пропуски остаются NaN (Д4: константа не подставляется)
    P = train.panel("dev")
    assert P["date"].max() <= pd.Timestamp("2021-12-31")
    Lv = feats.level_features(P)
    assert Lv["lv504"].notna().sum() < Lv["lv252"].notna().sum() < len(Lv)  # окно 504 даёт больше пропусков, чем 252


def test_small_step_ag_mk_lv_finite_positive_and_control_differs(dev):
    for st in ("AG", "MK", "LV"):
        fr, meta, nf = train.forecast(st, 42, "dev", years=[2017])
        assert len(fr) > 1000 and np.isfinite(fr["f"]).all() and (fr["f"] > 0).all() and nf == (234 if st == "AG" else 234 + (5 if st == "MK" else 4))
        assert set(fr["date"].dt.year) == {2017}
    a, _, _ = train.forecast("LV", 42, "dev", years=[2017])
    b, _, _ = train.forecast("LV", 42, "dev", years=[2017], lag=252)
    assert (a[["date", "ticker"]].to_numpy() == b[["date", "ticker"]].to_numpy()).all() and not np.allclose(a["f"], b["f"])  # сдвиг меняет прогноз
