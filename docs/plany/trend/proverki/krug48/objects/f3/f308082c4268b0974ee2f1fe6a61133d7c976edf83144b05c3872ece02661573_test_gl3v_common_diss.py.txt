"""L0-T: режим diss = печать диссертации: переобучение HAR-J воспроизводит D1 таблицы 1 до 4 знаков; мутант wf — нет.

Реальные данные (≈ 5 с); быстрые синтетические проверки режима diss — в test_gl3v_common_wf.py.
"""
from __future__ import annotations

import gl3v_helpers as H
import numpy as np
import pandas as pd
import pytest

PRINT = {1: 0.5241, 5: 0.7958, 22: 0.9608}  # D1 HAR-J, таблица 1 (4 знака)


def harj_d1(wf, panel, h, **kw):
    """HAR-J (МНК по ln-регрессорам, ln(y+1e-10)) по шагам wf.walk; D1 через настоящий evalq. Независимая от check11 запись."""
    data, evalq = H.real("data"), H.real("evalq")
    pr = data.pairs(panel, h).reset_index(drop=True)
    X = np.column_stack([np.nan_to_num(np.log(np.clip(pr[data.HARJ_DM1].to_numpy(float), 1e-10, None))), np.ones(len(pr))])
    y = np.log(pr["y"].to_numpy(float) + 1e-10)
    out = []
    for st in wf.walk(pr, "full", **kw):
        beta = np.linalg.lstsq(X[st.train], y[st.train], rcond=None)[0]
        t = pr.loc[st.test, ["date", "ticker", "y"]].rename(columns={"y": "rv"})
        t["f"] = np.exp(X[st.test] @ beta)
        out.append(t)
    L = evalq.align({"m": pd.concat(out, ignore_index=True)})
    return float(evalq.d1(L, ["m"])["m"])


def test_diss_reproduces_printed_d1():
    data, wf = H.real("data"), H.real("wf")
    panel = data.load("full", fill="median")
    for h in data.HORIZONS:
        assert round(harj_d1(wf, panel, h, mode="diss"), 4) == PRINT[h], f"h={h}"


def test_diss_mutants_do_not_reproduce_print():
    data = H.real("data")
    panel = data.load("full", fill="median")
    muts = {
        "diss_val_overlap": [("pr.index[date.dt.year < year - 1].to_numpy()", "pr.index[date.dt.year <= year - 1].to_numpy()"),
                             ("assert len(train) == 0 or date[train].max() < pd.Timestamp(year - 1, 1, 1)\n", "pass\n")],
        "diss_purged_by_tplus": [("train = pr.index[date.dt.year < year - 1].to_numpy()",
                                  "train = pr.index[(date.dt.year < year - 1) & (tp < pd.Timestamp(year - 1, 1, 1))].to_numpy()")],
        "diss_test_wrong_year": [("test = pr.index[date.dt.year == year].to_numpy()", "test = pr.index[date.dt.year == year - 1].to_numpy()")],
    }
    for tag, repl in muts.items():
        m = H.mutant("wf", *repl, tag=f"diss_print_{tag}")
        try:
            vals = {h: round(harj_d1(m, panel, h, mode="diss"), 4) for h in PRINT}
        except Exception:
            continue  # мутант ломается сам — тоже поймали
        assert vals != PRINT, f"мутант {tag} воспроизводит печать на всех горизонтах"
