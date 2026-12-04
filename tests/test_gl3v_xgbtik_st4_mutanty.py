"""xgbtik st4 (Т9): мутанты (копии пакета во временном каталоге; фрагмент не найден — тест падает).

Шум-0 панель (цель = опорный признак дня t): верная ячейка даёт ŷ = ln(x_t) точно, QLIKE и s² равны нулю — любое искажение base_margin видно.
Мутанты: маржа из дня t+1; маржа не подана при прогнозе; не подана в кривую валидации (настройка); не подана при s²-вал (общий выбор);
признак/строки другой бумаги; замена при x ≤ 0 пропущена (−inf) и при пропуске/inf (NaN в марже); опора rv_w подменена на rv_d;
среднее-замена взято по всем строкам (с прогнозным годом).
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st4_marzha as M

CELL, STG = "st4_cell.py", "st4_stages.py"
TUNE_MUTANTS = {
    "t_plus_1": (CELL, "x = df[c].to_numpy(dtype=float)", "x = df[c].shift(-1).to_numpy(dtype=float)"),
    "no_margin_at_predict": (CELL, "return bst.predict(_mk(df, te, cols, chain, fb_fin), iteration_range=(0, n)), s2_tr, fb_fin",
                             "return bst.predict(_dm(df[te], cols), iteration_range=(0, n)), s2_tr, fb_fin"),
    "no_margin_in_val_curve": (CELL, "_mk(df, va, cols, chain, fb_tr)\n    curve", "_dm(df[va], cols)\n    curve"),
    "other_ticker": (CELL, 'df = panel[panel["ticker"] == ticker]', 'df = panel[panel["ticker"] == "AAA"]'),
    "no_replace_nonpositive": (CELL, " & (x > 0)", ""),
    "no_replace_missing": (CELL, "np.isfinite(x) & ", ""),
    "anchor_w_replaced_by_d": (STG, '"n": ("rv_w", "rv_m")', '"n": ("rv_d", "rv_m")'),
}


def run_mut(tmp_path, fname, old, new, kind="tune", o="n"):
    pkg = H.mutant(tmp_path, fname, old, new)
    cellmod = H.mod(pkg, "st4_cell")
    df = M.spanel(target=M.OPORA[o])
    return M.tune(df, f"T9{o}_a", cellmod=cellmod) if kind == "tune" else M.common(df, f"T6_9{o}_a", cellmod=cellmod)


def caught(out, meta) -> bool:
    ok = set(out["ticker"]) == {"BBB"} and np.isfinite(out["yhat"]).all() and np.allclose(out["yhat"], out["y"], atol=1e-4)
    return not (ok and meta["qlike_val_best"] < 1e-8 and meta["s2_tr"] < 1e-8 and meta["s2_val"] < 1e-8)


def test_baseline_is_clean():  # без мутации те же проверки проходят (иначе мутанты ничего не доказывают)
    out, meta = M.tune(M.spanel(target="rv_w"), "T9n_a")
    assert not caught(out, meta)


@pytest.mark.parametrize("name", ["t_plus_1", "no_margin_at_predict", "no_margin_in_val_curve", "other_ticker", "anchor_w_replaced_by_d"])
def test_tune_mutants_caught(tmp_path, name):
    try:
        out, meta = run_mut(tmp_path, *TUNE_MUTANTS[name])
    except (AssertionError, ValueError):
        return  # мутант упал сам — тоже поймано
    assert caught(out, meta), name


def test_common_mutant_no_margin_in_s2_val_caught(tmp_path):
    out, meta = run_mut(tmp_path, CELL, "yv = bv.predict(_mk(df, va, cols, chain, fb_tr)", "yv = bv.predict(_dm(df[va], cols)", "common")
    assert caught(out, meta) and meta["s2_val"] > 1e-4


def test_common_mutant_t_plus_1_caught(tmp_path):
    out, meta = run_mut(tmp_path, *TUNE_MUTANTS["t_plus_1"], kind="common")
    assert caught(out, meta)


def test_margin_mutants_minus_inf_and_nan(tmp_path):
    df = M.spanel(target="rv_w")
    df.loc[df.index[::7], "rv_w"] = 0.0
    df.loc[df.index[3::7], "rv_w"] = np.nan
    df.loc[df.index[5::7], "rv_w"] = np.inf  # без isfinite маржа +inf (NaN при x > 0 отсекается и так — мутант эквивалентен только на NaN)
    for name in ("no_replace_nonpositive", "no_replace_missing"):
        cellmod = H.mod(H.mutant(tmp_path, *TUNE_MUTANTS[name]), "st4_cell")
        with np.errstate(all="ignore"):
            bad = cellmod.margin(df, ("rv_w", "rv_m"), -7.0)
        assert not np.isfinite(bad).all() or np.isnan(bad).any(), name
    good = M.C.margin(df, ("rv_w", "rv_m"), -7.0)  # верная версия: конечные значения, нули и пропуски заменены на rv_m
    assert np.isfinite(good).all()
    zero = df["rv_w"].to_numpy() == 0.0
    np.testing.assert_allclose(good[zero], np.log(df["rv_m"].to_numpy()[zero]))


def test_mutant_fallback_from_all_rows_caught(tmp_path):
    def blank(d):
        d.loc[d["ticker"] == "BBB", M.COLS[:3]] = np.nan
        return d
    df = M.spanel(target="jump", hit=blank)
    df["y5"] = df["y5"] * np.exp(5 * (df["date"] - df["date"].min()).dt.days / 2500)  # нестационарная цель: прогнозный год выше
    good = M.C.tune_cell(df, "T9d_a", "BBB", 5, 2018, M.COLS, H.GRID, 1, H.TEST_NS)[1]["fallback_final"]
    pkg = H.mutant(tmp_path, CELL, "fb_fin = float(np.mean(y[fin]))", "fb_fin = float(np.mean(y))")
    bad = H.mod(pkg, "st4_cell").tune_cell(df, "T9d_a", "BBB", 5, 2018, M.COLS, H.GRID, 1, H.TEST_NS)[1]["fallback_final"]
    assert abs(good - bad) > 0.05
