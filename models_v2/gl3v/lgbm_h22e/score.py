"""Счёт прохода 1 на dev: среда слоёв и база BAG (`lgbm_h22bag.score.build_world`, импорт), усреднённые члены F3 и MON по сохранённым обучениям (`lgbm_h22mo.member.Reader`, импорт),
BAG3 = ⅓ + ⅓ + ⅓ в ln с рядом кандидата, контроль со сдвигом 252, копия MON, кандидат сам. Слои — `lgbm_h22n.ens.layered`: параметры слоёв оцениваются PIT заново на каждом ряде.
Только dev (`define.check_cut`). Обучений нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22bag import score as SC, store
from models_v2.gl3v.lgbm_h22c import verd as W
from models_v2.gl3v.lgbm_h22e import cand as CD, define as DE
from models_v2.gl3v.lgbm_h22mo import member as MB, score as MS
from models_v2.gl3v.lgbm_h22n import ens, panel

TAG = {"H22-93": "T", "H22-94": "H", "H22-95": "S"}
KNOWN = {"ENS.K": 0.434424, "BAG": 0.459742, "BAG.b1-8": 0.459145, "MON.only": 0.426707}  # ответы: В17-BAG, В20-MON, строка задания
TOL = 5e-7


def layered(e, pre) -> np.ndarray:
    return ens.layered(e, pre)


def add_candidate(e, S: dict, cid: str, f3, mon, f3s, mons, x, xs, D: pd.DataFrame) -> None:
    """S[BAG3.<тег>.ALL] (+ по зёрнам), .CTL (X сдвинут на 252), .SOLO (X сам) под слоями."""
    k = f"BAG3.{TAG[cid]}"
    S[f"{k}.ALL"] = layered(e, DE.mean3(f3, mon, x))
    for s in DE.SEEDS:
        S[f"{k}.ALL.{s}"] = layered(e, DE.mean3(f3s[s], mons[s], xs[s]))
    S[f"{k}.CTL"] = layered(e, DE.mean3(f3, mon, DE.shift_cyclic(x, D["ticker"].to_numpy(), D["date"].to_numpy())))
    S[f"{k}.SOLO"] = layered(e, x)


def build(root) -> dict:
    """Все ряды листа: БАЗЫ (ENS.K, BAG, BAG8, «только MON»), копия MON (+ по зёрнам), три кандидата. Нет ряда члена или кандидата с текущим ключом — отказ в загрузчике."""
    w = SC.build_world(root)
    D, S, e = w["D"], w["S"], w["e"]
    DE.check_cut(D)
    pr, _, _, _ = panel.build_matrix(root)
    rd = MB.Reader(SC.Keys(pr, D), panel.data_sha(root), store.code_sha(), store.OUT)
    (f3, f3s), (mon, mons) = rd.member("F3", DE.B_ALL), rd.member("MON", DE.B_ALL)
    S["BAG.ALL"] = SC.ensemble(e, f3, mon)
    S["BAG8.ALL"] = SC.ensemble(e, rd.member("F3", DE.B8)[0], rd.member("MON", DE.B8)[0])
    MS.add_only(e, S, rd, "MON", "BAGM", DE.B_ALL, False)
    S["COPY.ALL"] = layered(e, DE.copy_mon(f3, mon))
    for s in DE.SEEDS:
        S[f"BAG.ALL.{s}"] = SC.ensemble(e, f3s[s], mons[s])
        S[f"COPY.ALL.{s}"] = layered(e, DE.copy_mon(f3s[s], mons[s]))
    cov, xser = [], {}
    for cid, (series, _) in CD.CANDS.items():
        frs = CD.frames(series, root)
        cov += [{"кандидат": cid, "ряд": series, "зерно": s, **CD.coverage(D, fr)} for s, fr in frs.items()]
        x, xs = CD.aligned(D, frs)
        xser[cid] = x
        add_candidate(e, S, cid, f3, mon, f3s, mons, x, xs, D)
    return {"w": w, "D": D, "S": S, "e": e, "rd": rd, "cov": pd.DataFrame(cov), "x": xser, "f3": f3, "mon": mon, "pre": {c: DE.mean3(f3, mon, xser[c]) for c in xser}}


def met_row(D: pd.DataFrame, S: dict, base: str, cand: str, seeds: bool) -> dict:
    """Метрики R2 кандидата к базе: М17, эффект, годы, бумаги, p DM, зёрна (если есть), условия."""
    m = W.met(D, S, base, cand, seeds)
    sg = m["seed_gains"] if seeds and m["seed_gains"] else [float("nan")] * 3
    return {"M17_база": m["m17_base"], "M17_dev": m["m17_cand"], "эффект_%": m["gain_pct"], **{f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])}, "лет_лучше": m["years_better"],
            "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"], **{f"зерно_{s}_%": g for s, g in zip(DE.SEEDS, sg)}, "условия_R2": W.cond_str(m)}
