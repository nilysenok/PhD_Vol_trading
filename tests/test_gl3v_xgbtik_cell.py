"""xgbtik: ячейка — чужая бумага, будущее не влияет, поправки s², диапазоны таблицы 2.6; известные ответы и мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import test_gl3v_xgbtik_helpers as H

from models_v2.gl3v.xgbtik import cell as C0

BASE = H.panel(seed=5)
JAN = pd.Timestamp(2018, 1, 1)


def own_only(c, df=BASE):
    """Ячейка бумаги BBB не зависит ни от чужих строк, ни от их чисел; строки прогноза — только её, только год Y."""
    out, meta = H.run(c, df)
    assert set(out["ticker"]) == {"BBB"} and out["date"].dt.year.eq(2018).all()
    sub = df[df["ticker"] == "BBB"]
    assert meta["n_test"] == len(out) == int(((sub["date"] >= JAN) & (sub["date"] < pd.Timestamp(2019, 1, 1)) & sub["y5"].notna()).sum())
    assert meta["n_train_final"] == int((sub["tp5"] < JAN).sum())
    other = df.copy()
    m = other["ticker"] != "BBB"
    other.loc[m, ["f0", "f1", "f2"]] += 100.0
    other.loc[m, "y5"] = other.loc[m, "y5"] * 7.0
    out2, meta2 = H.run(c, other)
    assert np.array_equal(out["yhat"], out2["yhat"]) and meta["params"] == meta2["params"] and meta["n_train_final"] == meta2["n_train_final"]
    return out


def future_silent(c):
    """Подмена признаков и целей после якоря не меняет модель и прогноз; цели с t⁺ в прогнозном году в обучение не входят."""
    out, meta = H.run(c, BASE)
    a = BASE.copy()
    late = a["date"] >= pd.Timestamp(2019, 1, 1)
    a.loc[late, ["f0", "f1", "f2", "y1", "y5", "y22"]] = 999.0  # всё после года Y
    a.loc[a["tp5"] >= JAN, "y5"] = 1e6  # цели, закрывающиеся в году Y и позже (в том числе у строк конца Y−1)
    out2, meta2 = H.run(c, a)
    assert np.array_equal(out["yhat"], out2["yhat"]) and meta["params"] == meta2["params"]
    assert meta["s2_tr"] == meta2["s2_tr"] and meta["s2_val"] == meta2["s2_val"] and meta["qlike_val"] == meta2["qlike_val"]


def test_cell_own_ticker_only():
    own_only(C0)


def test_cell_future_does_not_matter():
    future_silent(C0)


def test_cell_mutant_foreign_ticker_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", 'df = panel if pool else panel[panel["ticker"] == ticker]', "df = panel")
    with pytest.raises(AssertionError):
        own_only(H.mod(pkg, "cell"))


def test_cell_mutant_future_target_caught(tmp_path):
    pkg = H.mutant(tmp_path, "windows.py", "final_train = t < jy", "final_train = d < jy")
    with pytest.raises(AssertionError):
        future_silent(H.mod(pkg, "cell"))


def noisy_panel():
    """ln RV = шум: sd 0,2 до года Y−1 и sd 1,0 в году Y−1 (2017); признаки пустые → прогноз ≈ константа."""
    df = H.panel(tickers=("BBB",), seed=9)
    rng = np.random.default_rng(4)
    sd = np.where(df["date"].dt.year == 2017, 1.0, 0.2)
    ln = rng.normal(0, 1, len(df)) * sd
    for h in (1, 5, 22):
        df[f"y{h}"] = pd.Series(np.exp(ln)).shift(-h).to_numpy()
    df[["f0", "f1", "f2"]] = rng.normal(size=(len(df), 3))
    return df


def s2_known(c):
    out, meta = H.run(c, noisy_panel(), grid=[{**H.GRID[0], "learning_rate": 0.01}])
    # валидация (2017): остатки модели настройки, обученной на тихих годах → s² ≈ 1; обучение — смесь лет, в основном тихих
    assert 0.7 < meta["s2_val"] < 1.4, meta["s2_val"]
    assert meta["s2_tr"] < 0.5 * meta["s2_val"], (meta["s2_tr"], meta["s2_val"])
    assert (out["s2_val"] == meta["s2_val"]).all() and (out["s2_tr"] == meta["s2_tr"]).all()


def test_cell_s2_known_answer():
    s2_known(C0)


def test_cell_mutant_s2_swapped_caught(tmp_path):
    pkg = H.mutant(tmp_path, "cell.py", 'out["s2_tr"], out["s2_val"] = s2_tr, s2_val', 'out["s2_tr"], out["s2_val"] = s2_val, s2_tr')
    with pytest.raises(AssertionError):
        s2_known(H.mod(pkg, "cell"))


BAD = ({"learning_rate": 0.5}, {"max_depth": 9}, {"subsample": 0.95}, {"min_child_weight": 1.0}, {"reg_lambda": -0.1})


def refuses(c):
    """Каждое значение вне диапазона таблицы 2.6 отвергается ValueError, иначе AssertionError."""
    for bad in BAD:
        try:
            H.run(c, BASE, grid=[{**H.GRID[0], **bad}])
        except ValueError:
            continue
        raise AssertionError(f"параметр вне диапазона принят: {bad}")


def test_cell_refuses_out_of_range_param():
    refuses(C0)


def test_cell_mutant_range_check_off_caught(tmp_path):
    pkg = H.mutant(tmp_path, "grid.py", "if not (lo <= p[name] <= hi):", "if False:")
    with pytest.raises(AssertionError):
        refuses(H.mod(pkg, "cell"))
