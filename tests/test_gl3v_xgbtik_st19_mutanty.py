"""xgbtik st19 (круг 7, лист Л5): мутации — подложенная ошибка в КОПИИ пакета обязана быть поймана проверками листа (на исправленном коде те же проверки проходят).

Мутанты: оценка по среднему (цель метрики — среднее, а не RV дня t+h); окно цели t+2…t+h; окно цели t+1…t+h−1; поправка снята; знак остатка перепутан; цель обучения — RV одного дня;
в обучение входят строки с датой t+h в прогнозном году; строки без средней цели не исключены; остаток считается и по строкам с RV = 0.
"""
from __future__ import annotations

import numpy as np
import pytest
import test_gl3v_xgbtik_helpers as H
import test_gl3v_xgbtik_st12_helpers as T12
import test_gl3v_xgbtik_st14_helpers as T14
import test_gl3v_xgbtik_st19_cell as K
from test_gl3v_xgbtik_st14_helpers import eight  # noqa: F401  (фикстура)

from models_v2.gl3v.xgbtik import st19_cell as C0, st19_target as T0

CELL, TGT = "st19_cell.py", "st19_target.py"
CAUGHT = (AssertionError, ValueError, np.linalg.LinAlgError, KeyError, FloatingPointError, TypeError)
# (имя, файл, было, стало)
MUTANTS = [
    ("otsenka_po_sredney", CELL, "return _frame(c.df, c.te, h, c.rv, c.y, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)\n\n\ndef _final",
     "return _frame(c.df, c.te, h, np.exp(c.ym), c.ym, yhat, s2_tr, s2_val), meta, residuals(c.df, h, c.va, yv, c.rv, c.y)\n\n\ndef _final"),
    ("okno_celi_t2_th", TGT, "sliding_window_view(a, h).mean(axis=1)", "sliding_window_view(a, h)[:, 1:].mean(axis=1)"),
    ("okno_celi_t1_th1", TGT, "sliding_window_view(a, h).mean(axis=1)", "sliding_window_view(a, h)[:, :-1].mean(axis=1)"),
    ("popravka_snyata", CELL, "return mean_residual(c.rv[mask], c.y[mask], pred)", "return 0.0"),
    ("znak_ostatka", TGT, "(np.asarray(y, dtype=float) - np.asarray(yhat, dtype=float))[ok]", "(np.asarray(yhat, dtype=float) - np.asarray(y, dtype=float))[ok]"),
    ("cel_obucheniya_den", CELL, "ym = log_target(df, panel, ticker, h)", "ym = y"),
    ("budushchee_v_obuchenii", CELL, '"final_train": m["final_train"] & ok}', '"final_train": (df["date"] < pd.Timestamp(year, 1, 1)).to_numpy() & ok}'),
    ("stroki_bez_celi_ne_isklyucheny", CELL, 'm = {**m, "tune_train": m["tune_train"] & ok, "final_train": m["final_train"] & ok}', "pass"),
    ("ostatok_po_rv_nol", TGT, "ok = np.asarray(rv, dtype=float) > 0", "ok = np.asarray(rv, dtype=float) > -1"),
]


def target_broken(T) -> bool:
    """Известные ответы чистых функций цели на модуле T: True — хоть один не выполнен."""
    try:
        f = T.forward_mean(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
        rv = np.array([1.0, 2.0, 0.0, 4.0])
        y = np.log(rv + 1e-10)
        return not (np.allclose(f[:3], [2.0, 3.0, 4.0]) and np.isnan(f[3:]).all() and np.isclose(T.mean_residual(rv, y, y - 0.5), 0.5) and np.isclose(T.mean_residual(rv, y, y), 0.0)
                    and np.isclose(T.mean_residual(rv, y, np.array([0.0, 0.0, 100.0, 0.0])), np.log([1.0, 2.0, 4.0]).mean()))
    except CAUGHT:
        return True


def zero_differs(cm, df, root, h=5, year=2018) -> bool:
    """Справка T20c_0 расходится с независимым пересчётом (прогноз года, коэффициенты, средний остаток, цель метрики = RV дня t+h, число обучающих строк) или ячейка упала."""
    try:
        with np.errstate(all="ignore"):
            out, meta, _ = cm.zero_cell(df, "T20c_0", "BBB", h, year, T12.COLS, 1, root)
            yh, coef, b, tr, d = K.oracle_zero(df, "BBB", h, year)
        te = ((d["date"] >= T12.jan(year)) & (d["date"] < T12.jan(year + 1))).to_numpy()
        return not (np.allclose(out["yhat"], yh[te], atol=1e-9) and np.allclose(meta["har_final"], coef, atol=1e-8) and np.isclose(meta["bias_final"], b, atol=1e-9)
                    and np.allclose(out["rv"], d[f"y{h}"].to_numpy(float)[te]) and meta["n_train_final"] == int(tr.sum()))
    except CAUGHT:
        return True


def future_changes(cm, df, root) -> bool:
    """Замена цен/RV строк года прогноза и позже меняет модель (опору, остатки) справки — признак заглядывания вперёд."""
    df2 = df.copy()
    after = df2["date"] >= T12.jan(2018)
    for col in ("y1", "y5", "y22", "rv"):
        df2.loc[after, col] = df2.loc[after, col] * 7.0 + 1.0
    try:
        with np.errstate(all="ignore"):
            a = cm.zero_cell(df, "T20c_0", "BBB", 5, 2018, T12.COLS, 1, root)[1]
            b = cm.zero_cell(df2, "T20c_0", "BBB", 5, 2018, T12.COLS, 1, root)[1]
        return any(a[k] != b[k] for k in ("har_final", "bias_final", "s2_tr", "n_train_final"))
    except CAUGHT:
        return True


def setup_cell(pkg, tmp_path):
    cells = tmp_path / "cells"
    cells.mkdir()
    T14.write_gains(cells, 5, [2017])
    H.mod(pkg, "st14_stages").K_SEL = 3
    return cells


def gap_panel():
    """Панель с пропуском y1 в обучении (у строк без средней цели в окне)."""
    def post(d):
        d.loc[(d["ticker"] == "BBB") & (d["date"] == np.datetime64("2016-06-15")), "y1"] = np.nan
        return d
    return K.panel19(post)


def test_true_code_passes_all_checks(tmp_path, eight):  # noqa: F811
    cells = tmp_path / "cells"
    cells.mkdir()
    T14.write_gains(cells, 5, [2017])
    from models_v2.gl3v.xgbtik import st14_stages
    k, st14_stages.K_SEL = st14_stages.K_SEL, 3
    try:
        assert not target_broken(T0)
        assert not zero_differs(C0, K.panel19(), cells) and not zero_differs(C0, gap_panel(), cells) and not future_changes(C0, K.panel19(), cells)
    finally:
        st14_stages.K_SEL = k


@pytest.mark.parametrize("name,fname,old,new", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_caught(name, fname, old, new, tmp_path, eight):  # noqa: F811
    pkg = H.mutant(tmp_path, fname, old, new)
    cells = setup_cell(pkg, tmp_path)
    cm = H.mod(pkg, "st19_cell")
    caught = target_broken(H.mod(pkg, "st19_target")) or zero_differs(cm, K.panel19(), cells) or zero_differs(cm, gap_panel(), cells) or future_changes(cm, K.panel19(), cells)
    assert caught, f"мутант {name} не пойман"
