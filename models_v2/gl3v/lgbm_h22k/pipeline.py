"""Конвейер кандидата на окне (dev или full): кадр и базовый ряд — `lgbm_h22g` без изменений; затем слой K1 последним. Один код для dev и full (PIT: строка видит только d и раньше).

Порядок чтения (для `--gate`): панель и ряды окна → свод и сверка (предикат даты реестра при чтении) → бары (предикат begin при чтении). Обучений нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22f import frame as F
from models_v2.gl3v.lgbm_h22g import frame, run
from models_v2.gl3v.lgbm_h22k import bars, events as EVT, layer
from models_v2.gl3v.lgbm_h22k import window as W


def k1_inputs(root, win, e, P: pd.DataFrame, log: list | None = None) -> dict:
    """События с датой гэпа, закрытия, календарь панели, t⁺ строк по календарю на d и g² по строкам кадра `e.D`."""
    ev, cnt, src = EVT.load(root, win)
    cal_dates = np.unique(P["date"].to_numpy("datetime64[ns]"))
    evg = EVT.with_gap(ev, cal_dates)
    close = bars.closes(root, win, log=log)
    D = e.D
    tp = layer.target_rows(e.days, e.dates_u, e.codes)
    date, tk = D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy()
    g2 = layer.g2_rows(date, tk, tp, evg, close)
    tpp = D["tp"].to_numpy("datetime64[ns]")
    tcount = {"rows": len(D), "nat": int(np.isnat(tp).sum()), "differs_from_panel": int((~np.isnat(tp) & (tp != tpp)).sum())}
    return {"ev": evg, "ev_all": ev, "counts": cnt, "src": src, "close": close, "cal": cal_dates, "tp": tp, "g2": g2, "no_gap": len(ev) - len(evg), "target_counts": tcount}


def build(root, win, cand: W.Cand, log: list | None = None) -> dict:
    """{e, P, S (базовые ряды), k (K1-входы), f (финальный ряд кандидата: база + K1)}."""
    P = F.read_panel(root, win, log)
    e = frame.build(root, win, cand.base, log, P=P)
    S = run.series_of(cand.base, e)
    k = k1_inputs(root, win, e, P, log)
    return {"e": e, "P": P, "S": S, "k": k, "f": layer.apply(S[cand.base.final], k["g2"])}
